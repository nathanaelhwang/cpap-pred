# Fit cubic Gaussian latent-class CPAP trajectories using lcmm.
# Use the day-8 landmark and questionnaire-complete cohort options in README.md.

suppressMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(lcmm); library(arrow); library(data.table); library(ggplot2)
})

# ---------------------------------------------------------------------------
# Paths / args
# ---------------------------------------------------------------------------
TRAJ_DIR <- "data/final_v4_traj"
COHORT_MAP_15K <- "data/final_v4_earlycpap/_cohort_row_map.csv"
REPO     <- normalizePath(".", winslash = "/")

opt <- function(flag, default) {
  a <- commandArgs(TRUE); i <- match(flag, a)
  if (is.na(i) || i == length(a)) default else a[i + 1]
}
ANALYSIS_DIR <- opt("--analysis-dir", "")
if (nzchar(ANALYSIS_DIR)) {
  RES_DIR <- ANALYSIS_DIR
  MOD_DIR <- file.path(ANALYSIS_DIR, "models")
  IMG_DIR <- file.path(ANALYSIS_DIR, "figures")
} else {
  RES_DIR <- file.path(REPO, "results/trajectory")
  MOD_DIR <- file.path(REPO, "models/trajectory")
  IMG_DIR <- file.path(REPO, "images/plots/trajectory")
}
for (d in c(RES_DIR, MOD_DIR, IMG_DIR)) dir.create(d, recursive = TRUE, showWarnings = FALSE)

SUBSAMPLE <- as.integer(opt("--subsample", 20000))
KMAX      <- as.integer(opt("--kmax", 8))
DEGREE    <- as.integer(opt("--degree", 3))
NPROC     <- as.integer(opt("--nproc", 8))
SEED      <- as.integer(opt("--seed", 42))
COHORT    <- opt("--cohort", "74k")
FINAL_K   <- suppressWarnings(as.integer(opt("--final-k", NA)))
REPS      <- as.integer(opt("--reps", 0))   # >0 => gridsearch restarts
SERIES    <- opt("--series", "mean_hrs_night")
FIT_SPLIT <- opt("--fit-split", "main")     # rows the model is ESTIMATED on
HOLDOUT   <- as.numeric(opt("--holdout-frac", 0))
HOLD_SEED <- as.integer(opt("--holdout-seed", 42))
BLOCK     <- as.integer(opt("--week-block", 1))   # 2 = fortnightly, for K selection
KMIN      <- as.integer(opt("--kmin", 1))
# lcmm's convergence is erratic at large n: the same K=4 fit converged in 2.6 min
# at n=5,000 but had burned 276 CPU-minutes unconverged at n=20,000. More data
# sharpens the likelihood and makes the second-derivative criterion (convG) harder
# to satisfy. Cap the iterations so one pathological K records conv!=1 and the
# sweep continues, instead of stalling the whole run.
MAXITER   <- as.integer(opt("--maxiter", 300))
LANDMARK  <- as.integer(opt("--start-week", 0))   # 5 = the Design-B grid
WRITE_ASSIGN <- tolower(opt("--write-assignment", "true")) %in%
  c("1", "true", "yes")
FORCE_REFIT <- tolower(opt("--force-refit", "false")) %in%
  c("1", "true", "yes")
SFX       <- if (LANDMARK > 0) sprintf("_w%02d", LANDMARK) else ""
if (!COHORT %in% c("74k", "15k")) stop("--cohort must be 74k or 15k")
COHORT_TAG <- if (COHORT == "74k") "" else paste0("_", COHORT)
SEED_TAG   <- if (SEED == 42) "" else sprintf("_seed%d", SEED)
HOLD_SEED_TAG <- if (HOLDOUT > 0 && HOLD_SEED != 42)
  sprintf("_hoseed%d", HOLD_SEED) else ""
FIT_TAG <- if (FIT_SPLIT == "main") "" else
  paste0("_fit", gsub("[^[:alnum:]]+", "-", FIT_SPLIT))
CONTROL_TAG <- paste0(if (REPS > 0) sprintf("_rep%d", REPS) else "",
                      if (MAXITER != 300) sprintf("_mi%d", MAXITER) else "")

cat(sprintf("cohort=%s series=%s subsample=%d kmin=%d kmax=%d degree=%d block=%d nproc=%d fit-split=%s%s\n",
            COHORT, SERIES, SUBSAMPLE, KMIN, KMAX, DEGREE, BLOCK, NPROC, FIT_SPLIT,
            if (LANDMARK > 0) sprintf(" landmark=w%d", LANDMARK) else ""))

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
dt <- as.data.table(read_parquet(file.path(TRAJ_DIR, sprintf("traj_long_74k%s.parquet", SFX))))
map <- fread(file.path(TRAJ_DIR, sprintf("_traj_row_map%s.csv", SFX)))
if (COHORT == "15k") {
  cohort_map <- fread(COHORT_MAP_15K, select = c("MRN", "split", "first_used"))
  if (anyDuplicated(cohort_map$MRN)) stop("15k cohort map has duplicate patient keys")
  map[, first_used := as.IDate(first_used)]
  cohort_map[, first_used := as.IDate(first_used)]
  cohort_map[, feature_row_id := seq_len(.N) - 1L, by = split]
  map <- merge(map, cohort_map, by = "MRN", suffixes = c("", "_cohort"))
  if (any(map$split != map$split_cohort)) stop("15k cohort split disagrees with trajectory map")
  anchor_bad <- is.na(map$first_used) | is.na(map$first_used_cohort) |
    map$first_used != map$first_used_cohort
  anchor_check <- data.table(
    n_trajectory_eligible = nrow(map),
    anchor_mismatch_n = sum(anchor_bad)
  )
  fwrite(anchor_check,
         file.path(RES_DIR, sprintf("gbtm_anchor_check%s%s.csv", SFX, COHORT_TAG)))
  if (any(anchor_bad)) stop("early-feature and trajectory first-use anchors disagree")
  map[, c("split_cohort", "first_used_cohort") := NULL]
  dt <- dt[traj_id %in% map$traj_id]
  cat(sprintf("15k filter: %s trajectory-eligible patients (%s main, %s temporal)\n",
              format(nrow(map), big.mark = ","),
              format(map[split == "main", .N], big.mark = ","),
              format(map[split == "temp", .N], big.mark = ",")))
}
setnames(dt, "traj_id", "id")
dt <- merge(dt, map[, .(id = traj_id, split)], by = "id")

# Optional coarsening for the K-selection phase. A cubic has 4 coefficients and
# cannot use 52 weekly points: fitting the same K on fortnightly means agrees with
# the weekly fit at ARI 0.9895 (18 patients of 5,000 reassigned) for 2x the speed,
# 4-weekly at 0.9738 for 3x. Select K coarse, then fit the final model at
# --week-block 1 so the reported trajectories keep full resolution.
if (BLOCK > 1) {
  w0 <- min(dt$wk)
  dt <- dt[, .(mean_hrs_night = mean(mean_hrs_night),
               pct_nights_used = mean(pct_nights_used),
               hrs_when_used = mean(hrs_when_used, na.rm = TRUE),
               transmitting = mean(transmitting)),
           by = .(id, split, wk = w0 + ((wk - w0) %/% BLOCK) * BLOCK)]
  cat(sprintf("week-block %d: %d timepoints per patient\n", BLOCK, uniqueN(dt$wk)))
}
dt[, y := get(SERIES)]
# Time rescaled to [0,1] from the ACTUAL week range, so this is correct for a
# landmark grid (weeks 5-51) and any blocking, not just weeks 0-51.
WK_LO <- min(dt$wk); WK_HI <- max(dt$wk)
dt[, t := (wk - WK_LO) / (WK_HI - WK_LO)]

fit_ids <- if (FIT_SPLIT == "all") map$traj_id else map[split == FIT_SPLIT, traj_id]

# For an honest prediction evaluation the trajectory model must not see the test
# patients: class definitions estimated on ALL of `main` are partly shaped by the
# very rows the downstream classifier is then scored on. With --holdout-frac the
# model is estimated on the train portion only and every other patient is assigned
# from the frozen fit via predictClass(). The R assignment is authoritative for
# downstream Python alignment; this split is not intended to reproduce sklearn's
# different RNG and rounding rules. Leave it at 0 for descriptive phenotyping.
if (HOLDOUT > 0) {
  set.seed(HOLD_SEED)
  test_ids <- sample(fit_ids, round(HOLDOUT * length(fit_ids)))
  est_ids  <- setdiff(fit_ids, test_ids)
} else { test_ids <- integer(0); est_ids <- fit_ids }

cat(sprintf("grid: %s patient-weeks, %s patients | estimate on %s, holdout %s, temporal %s\n",
            format(nrow(dt), big.mark = ","), format(uniqueN(dt$id), big.mark = ","),
            format(length(est_ids), big.mark = ","), format(length(test_ids), big.mark = ","),
            format(uniqueN(dt$id) - length(fit_ids), big.mark = ",")))

set.seed(SEED)
sub_ids <- if (SUBSAMPLE >= length(est_ids)) est_ids else sample(est_ids, SUBSAMPLE)
# Assigned into the global environment under stable names because the model call is
# built as text and eval'd there (see fit_k) -- predictY reads the FORMULA out of
# the stored call, so passing `fixed = F_FIXED` leaves a symbol it cannot subset
# ("object of type 'symbol' is not subsettable") and every downstream class-profile
# extraction fails. Naming the data rather than inlining it also keeps the .rds
# small: `do.call` would embed the whole 4M-row frame in the saved call.
D_SUB  <<- as.data.frame(dt[id %in% sub_ids, .(id, t, y)])
D_FULL <<- as.data.frame(dt[id %in% est_ids, .(id, t, y)])
# Cache keys carry the requested subsample, model controls, and split definition.
# Using the requested size keeps the fitting and plotting scripts in agreement
# when the request exceeds the eligible population; diagnostics still record the
# actual fitted n. The full-fit key also records which selection sample supplied
# its warm start.
HO_TAG   <- paste0(if (HOLDOUT > 0) sprintf("_ho%02d", round(HOLDOUT * 100)) else "",
                   if (BLOCK > 1) sprintf("_b%d", BLOCK) else "", SFX,
                   COHORT_TAG, SEED_TAG, HOLD_SEED_TAG, FIT_TAG, CONTROL_TAG)
SUB_TAG  <- sprintf("sub%d_d%d%s", SUBSAMPLE, DEGREE, HO_TAG)
FULL_TAG <- sprintf("full_d%d%s_initsub%d", DEGREE, HO_TAG, SUBSAMPLE)

# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
poly_rhs <- function(d) paste(vapply(seq_len(d),
  function(j) if (j == 1) "t" else sprintf("I(t^%d)", j), ""), collapse = " + ")
RHS <- poly_rhs(DEGREE)

#' Nagin's diagnostics. BIC comes from lcmm and is already on the number of
#' SUBJECTS (verified: -2*loglik + npm*log(ns)), which is the GBTM convention --
#' an observation-based BIC would be far more permissive at 52 weeks per patient.
diagnostics <- function(m, K) {
  if (K == 1) return(data.table(entropy = NA_real_, min_class_pct = 100,
                                min_appa = NA_real_, min_occ = NA_real_,
                                appa = "", occ = "", sizes = "100.0"))
  if (m$conv != 1 || is.null(m$pprob) || anyNA(m$pprob$class))
    return(data.table(entropy = NA_real_, min_class_pct = NA_real_,
                      min_appa = NA_real_, min_occ = NA_real_, appa = "", occ = "",
                      sizes = sprintf("DIVERGED(conv=%d)", m$conv)))
  P <- as.matrix(m$pprob[, paste0("prob", seq_len(K)), drop = FALSE])
  P[P < 1e-300] <- 1e-300
  ent <- 1 - sum(-P * log(P)) / (nrow(P) * log(K))
  cls <- m$pprob$class
  pi_k <- colMeans(P)                        # ML estimate of class proportions
  share <- as.numeric(table(factor(cls, levels = seq_len(K)))) / length(cls)
  appa <- vapply(seq_len(K), function(k)
    if (sum(cls == k) == 0) NA_real_ else mean(P[cls == k, k]), 0)
  occ <- (appa / (1 - appa)) / (pi_k / (1 - pi_k))
  data.table(entropy = ent, min_class_pct = min(share) * 100,
             min_appa = min(appa, na.rm = TRUE), min_occ = min(occ, na.rm = TRUE),
             appa = paste(round(appa, 3), collapse = "|"),
             occ = paste(round(occ, 1), collapse = "|"),
             sizes = paste(round(share * 100, 1), collapse = "|"))
}

#' Fit one K. The hlme call is assembled as TEXT and eval'd in the global
#' environment so the stored call carries a literal formula (predictY requirement,
#' see the D_SUB/D_FULL note above) and a data SYMBOL rather than the data itself.
#' `dname` is the name of a global data frame; warm starts are passed via M_INIT.
fit_k <- function(K, dname, tag, B_init = NULL) {
  f <- file.path(MOD_DIR, sprintf("gbtm_%s_%s_k%d.rds", SERIES, tag, K))
  if (file.exists(f) && !FORCE_REFIT) {
    cat(sprintf("  K=%d  [cached]\n", K)); return(readRDS(f))
  }
  if (file.exists(f)) cat(sprintf("  K=%d  [forced refit]\n", K))
  t0 <- Sys.time()
  M_INIT <<- B_init
  mix <- sprintf("hlme(y ~ %s, mixture = ~ %s, subject = 'id', ng = %d, data = %s,
                  %%s verbose = FALSE, nproc = %d, maxiter = %d)",
                 RHS, RHS, K, dname, NPROC, MAXITER)
  txt <- if (K == 1) {
    sprintf("hlme(y ~ %s, subject = 'id', ng = 1, data = %s, verbose = FALSE,
             nproc = %d, maxiter = %d)", RHS, dname, NPROC, MAXITER)
  } else if (REPS > 0) {
    # Random departures from the 1-class solution, best log-likelihood wins.
    # Mixture likelihoods are multimodal; a single start can land on a local max
    # and silently produce a class structure that is an artefact of the start.
    # gridsearch supplies its own starting values, so the inner call takes no B.
    sprintf("gridsearch(%s, rep = %d, maxiter = 15, minit = M_INIT)",
            sprintf(mix, ""), REPS)
  } else sprintf(mix, "B = M_INIT,")
  m <- eval(parse(text = txt), envir = globalenv())
  el <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  cat(sprintf("  K=%d  conv=%d  loglik=%.1f  BIC=%.1f  %d it  %.1f min%s\n",
              K, m$conv, m$loglik, m$BIC, m$niter, el,
              if (m$conv != 1) "   <-- DID NOT CONVERGE, BIC unreliable" else ""))
  attr(m, "elapsed_min") <- el
  saveRDS(m, f); m
}

row_for <- function(m, K, phase, n_pat) {
  cbind(data.table(cohort = COHORT, seed = SEED, series = SERIES, phase = phase,
                   K = K, degree = DEGREE,
                   n_patients = n_pat, npm = length(m$best), conv = m$conv,
                   niter = m$niter, loglik = m$loglik, AIC = m$AIC, BIC = m$BIC,
                   elapsed_min = round(attr(m, "elapsed_min") %||% NA_real_, 2)),
        diagnostics(m, K))
}
`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------------------------------------------------------------------------
# Phase 1 -- select K on the subsample
# ---------------------------------------------------------------------------
stats_file <- file.path(RES_DIR, sprintf("gbtm_fitstats_%s%s.csv", SERIES, HO_TAG))
if (is.na(FINAL_K)) {
  cat(sprintf("\n=== phase 1: K selection on %s patients ===\n",
              format(length(sub_ids), big.mark = ",")))
  m1 <- fit_k(1, "D_SUB", SUB_TAG)
  rows <- list(row_for(m1, 1, "select", length(sub_ids)))
  for (K in max(2, KMIN):KMAX) {
    m <- fit_k(K, "D_SUB", SUB_TAG, B_init = m1)
    rows[[length(rows) + 1]] <- row_for(m, K, "select", length(sub_ids))
    fwrite(rbindlist(rows), stats_file)   # written each K so a kill keeps the prefix
  }
  st <- rbindlist(rows)
  cat("\n--- selection table ---\n")
  print(st[, .(K, loglik = round(loglik), BIC = round(BIC), entropy = round(entropy, 3),
               min_class_pct = round(min_class_pct, 1), min_appa = round(min_appa, 3),
               min_occ = round(min_occ, 1), sizes)])
  cat("\nNOTE: at this n, BIC decreases almost monotonically in K and will not pick\n")
  cat("a stopping point on its own. Choose K on min class size (>=5%), APPA (>=0.7),\n")
  cat("OCC (>=5), entropy, and whether the extra class is a distinct SHAPE rather\n")
  cat("than another level. Then rerun with --final-k.\n")
  quit(save = "no")
}

# ---------------------------------------------------------------------------
# Phase 2 -- refit the chosen K on the full cohort, warm-started
# ---------------------------------------------------------------------------
cat(sprintf("\n=== phase 2: refit K=%d on %s patients ===\n",
            FINAL_K, format(length(est_ids), big.mark = ",")))
m_sub <- readRDS(file.path(MOD_DIR, sprintf("gbtm_%s_%s_k%d.rds", SERIES, SUB_TAG, FINAL_K)))
m1f <- fit_k(1, "D_FULL", FULL_TAG)
mf <- fit_k(FINAL_K, "D_FULL", FULL_TAG, B_init = m_sub$best)

st <- if (file.exists(stats_file)) fread(stats_file) else data.table()
if (nrow(st)) {
  st <- st[!(phase == "final" & K == FINAL_K & degree == DEGREE &
               n_patients == length(est_ids))]
}
fwrite(rbind(st, row_for(mf, FINAL_K, "final", length(est_ids)), fill = TRUE), stats_file)
print(diagnostics(mf, FINAL_K))

# --- class-mean trajectories (model-implied and observed) ------------------
wks <- sort(unique(dt$wk))
grid <- data.frame(t = (wks - WK_LO) / (WK_HI - WK_LO))
pred <- predictY(mf, grid, var.time = "t")$pred
prof <- data.table(wk = wks, as.data.table(pred))
setnames(prof, c("wk", paste0("class", seq_len(FINAL_K))))
prof <- melt(prof, id.vars = "wk", variable.name = "class", value.name = "fitted")
prof[, class := as.integer(sub("class", "", class))]

# Assign EVERY patient from the frozen model: estimation rows should reproduce
# mf$pprob exactly, while holdout and temporal rows are scored out of sample. This
# is what makes the downstream classifier honest -- the test patients' class labels
# come from a model that never saw them.
ALL_DAT <<- as.data.frame(dt[, .(id, t, y)])
assign <- as.data.table(predictClass(mf, newdata = ALL_DAT))
setnames(assign, "id", "traj_id")
assign[, max_post := do.call(pmax, .SD), .SDcols = paste0("prob", seq_len(FINAL_K))]
assign[, set := fifelse(traj_id %in% est_ids, "train",
                fifelse(traj_id %in% test_ids, "test", "temp"))]

# Gate: re-scoring the estimation rows must return the model's own assignments.
# A mismatch means predictClass and the fit disagree, and every out-of-sample label
# would be suspect.
chk <- merge(assign[set == "train", .(traj_id, class)],
             data.table(traj_id = mf$pprob$id, ref = mf$pprob$class), by = "traj_id")
agree <- mean(chk$class == chk$ref)
if (agree < 0.999) stop(sprintf("predictClass reproduces only %.3f%% of the in-sample
  assignments -- out-of-sample labels cannot be trusted", agree * 100))
cat(sprintf("predictClass reproduces %.2f%% of in-sample assignments (n=%s)\n",
            agree * 100, format(nrow(chk), big.mark = ",")))
print(assign[, .N, by = set])

# Observed means per class -- the honest overlay. A GBTM whose fitted curves do not
# track the observed class means is misspecified regardless of how good BIC looks.
obs <- merge(dt[id %in% est_ids], assign[, .(id = traj_id, class)], by = "id")
obs_m <- obs[, .(observed_hrs = mean(mean_hrs_night),
                 observed_pct = mean(pct_nights_used),
                 observed_hrs_when_used = mean(hrs_when_used, na.rm = TRUE),
                 pct_transmitting = mean(transmitting) * 100,
                 n = .N), by = .(class, wk)]
prof <- merge(prof, obs_m, by = c("class", "wk"), all.x = TRUE)

fwrite(prof, file.path(RES_DIR, sprintf("gbtm_classprofiles_%s%s_k%d.csv", SERIES, HO_TAG, FINAL_K)))
# Keep the repository artifact identifier-free. `traj_id` plus the split-local
# `row_id` is sufficient to align with the stored feature matrices when needed;
# direct patient identifiers remain only in the protected off-repository map.
if (WRITE_ASSIGN) {
  map_columns <- intersect(c("traj_id", "split", "row_id", "feature_row_id"), names(map))
  fwrite(merge(assign, map[, ..map_columns], by = "traj_id"),
         file.path(RES_DIR, sprintf("gbtm_assign_%s%s_k%d.csv", SERIES, HO_TAG, FINAL_K)))
} else {
  cat("assignment write skipped (--write-assignment false)\n")
}

sz <- assign[, .(n = .N, pct = round(.N / nrow(assign) * 100, 1)), by = class][order(class)]
print(sz)

x_label <- if (LANDMARK > 0) {
  sprintf("week since first PAP use (first plotted week = days %d-%d)",
          LANDMARK * 7 + 1, (LANDMARK + 1) * 7)
} else {
  "week since first PAP use"
}
window_label <- sprintf("calendar days %d-%d after first positive-use night",
                        LANDMARK * 7 + 1,
                        (max(prof$wk, na.rm = TRUE) + 1) * 7)
y_label <- if (SERIES == "mean_hrs_night") "mean hours/night" else gsub("_", " ", SERIES)
x_breaks <- unique(c(min(prof$wk),
                     seq(10, floor(max(prof$wk) / 10) * 10, by = 10)))

p <- ggplot(prof, aes(wk, fitted, colour = factor(class))) +
  geom_line(aes(y = observed_hrs, group = class), linetype = "22", alpha = .55) +
  geom_line(linewidth = 1) +
  scale_x_continuous(limits = range(prof$wk), breaks = x_breaks,
                     expand = expansion(mult = c(0, 0.01))) +
  labs(x = x_label, y = y_label, colour = "class",
       title = sprintf("GBTM, %d classes (solid = fitted, dashed = observed mean)", FINAL_K),
       subtitle = sprintf("estimated on n = %s; %s; missing week counted as 0",
                          format(length(est_ids), big.mark = ","), window_label)) +
  theme_minimal(base_size = 11)
ggsave(file.path(IMG_DIR, sprintf("gbtm_%s%s_k%d.png", SERIES, HO_TAG, FINAL_K)), p,
       width = 9, height = 5.5, dpi = 150)

cat(sprintf("\ndone -> %s | %s\n", RES_DIR, IMG_DIR))
