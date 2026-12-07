# Regenerate the missing-value reference values used by tests/test_r_parity_missing.py.
# Run from the repository root:  Rscript tests/data/make_reference_missing.R
# Reference: limma 3.62.1 (R 4.x).  Checked against the 3.68.5 source (Bioconductor RELEASE_3_23): eBayes, .ebayes,
# squeezeVar, .squeezeVar, fitFDist, fitFDistRobustly, fitFDistUnequalDF1, lm.series, lmFit, contrasts.fit and
# trigammaInverse are identical to 3.62.1 except that 3.66 added an optional `span` argument (default NULL = unchanged
# behaviour) to eBayes/squeezeVar/fitFDistUnequalDF1, so these references are valid for 3.68.5 as well.
# missing_input.tsv: one matrix per `input`; missing_ref.tsv: one block per `case`.
# Inputs: 8 samples (A1-A4, B1-B4), 8% missing values, outputs of lmFit -> contrasts.fit -> eBayes.
suppressMessages(library(limma))
stopifnot(as.character(packageVersion("limma")) %in% c("3.62.1", "3.68.5"))
d <- "tests/data"
g17 <- function(x) sprintf("%.17g", x)
set.seed(20261206)
ng <- 300; g <- factor(rep(c("A", "B"), each = 4))
mu <- rnorm(ng, 8, 2)
sd <- 0.4 * exp(-0.15 * (mu - 8)) * sqrt(8 / rchisq(ng, 8))        # mean-dependent, heteroscedastic: finite d0
mk <- function(outliers = 0) {
    s <- sd; if (outliers) { i <- sample(ng, outliers); s[i] <- s[i] * 8 }
    de <- rbinom(ng, 1, 0.2) * rnorm(ng, 0, 1.5)
    Y <- mu + outer(de, as.numeric(g == "B")) + matrix(rnorm(ng * 8), ng) * s
    dimnames(Y) <- list(sprintf("g%03d", 1:ng), c(paste0("A", 1:4), paste0("B", 1:4)))
    Y
}
mask <- function(Y) { Y[sample(length(Y), round(0.08 * length(Y)))] <- NA; Y }
cases <- list()
Y0 <- mk(); cases$complete <- Y0
Yn <- mask(Y0); cases$nan <- Yn
Ys <- Yn                                                            # special genes
Ys[1, 1:4] <- NA                                                   # g001: group A unobserved
Ys[2, 5:8] <- NA                                                   # g002: group B unobserved
for (i in 3:5) { Ys[i, ] <- NA; Ys[i, c(1, 5)] <- Y0[i, c(1, 5)] } # g003-5: one obs per group, df = 0
for (i in 6:8) Ys[i, ] <- rep(c(5.5, 7.25), each = 4)               # g006-8: zero variance
Ys[9, ] <- NA                                                      # g009: no data at all
Ys[10, c(2:4, 6:8)] <- NA                                          # g010: one obs per group again
cases$special <- Ys
# same without the zero-variance genes: their sigma is exactly 0 or ~1e-16 depending on the QR rounding, which decides
# whether limma counts them as informative (x > 0), so a different parametrisation is not comparable bit for bit
Ys2 <- Ys; Ys2[6:8, ] <- Y0[6:8, ]; cases$special2 <- Ys2
Yo <- mk(outliers = 12); cases$robust <- mask(Yo); cases$robust_complete <- Yo

run <- function(name, input, design, cm, ...) {
    Y <- cases[[input]]
    fit <- suppressWarnings(lmFit(Y, design))
    fit <- contrasts.fit(fit, cm)
    fit <- suppressWarnings(eBayes(fit, ...))
    k <- ncol(cm); col <- function(m, j) if (j <= k) g17(m[, j]) else rep("NA", nrow(m))
    data.frame(case = name, input = input, gene = rownames(Y),
               coef1 = col(fit$coefficients, 1), coef2 = col(fit$coefficients, 2),
               su1 = col(fit$stdev.unscaled, 1), su2 = col(fit$stdev.unscaled, 2),
               sigma = g17(fit$sigma), df_residual = g17(fit$df.residual),
               df_prior = g17(rep_len(fit$df.prior, nrow(Y))), s2_prior = g17(rep_len(fit$s2.prior, nrow(Y))),
               s2_post = g17(fit$s2.post), t1 = col(fit$t, 1), t2 = col(fit$t, 2),
               p1 = col(fit$p.value, 1), p2 = col(fit$p.value, 2), df_total = g17(fit$df.total),
               B1 = col(fit$lods, 1), B2 = col(fit$lods, 2), stringsAsFactors = FALSE)
}
D1 <- model.matrix(~ 0 + g); cm1 <- matrix(c(-1, 1), 2)
D2 <- model.matrix(~ g);     cm2 <- cbind(c(0, 1), c(1, 1))        # non-orthogonal coefficients
out <- list()
out$complete <- run("complete", "complete", D1, cm1)
out$nan <- run("nan", "nan", D1, cm1)
out$nan_legacy <- run("nan_legacy", "nan", D1, cm1, legacy = TRUE)
out$special <- run("special", "special", D1, cm1)
out$trend <- run("trend", "nan", D1, cm1, trend = TRUE)
out$trend_complete <- run("trend_complete", "complete", D1, cm1, trend = TRUE)
out$robust <- run("robust", "robust", D1, cm1, robust = TRUE)
out$robust_complete <- run("robust_complete", "robust_complete", D1, cm1, robust = TRUE)
out$design2 <- run("design2", "special2", D2, cm2)
res <- do.call(rbind, out)
write.table(res, file.path(d, "missing_ref.tsv"), sep = "\t", quote = FALSE, row.names = FALSE, na = "NA")
inp <- do.call(rbind, lapply(names(cases)[!vapply(cases, is.null, TRUE)], function(n) {
    Y <- cases[[n]]; data.frame(input = n, gene = rownames(Y), apply(Y, 2, function(v) ifelse(is.na(v), "NA", g17(v))),
                                stringsAsFactors = FALSE) }))
write.table(inp, file.path(d, "missing_input.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("limma", as.character(packageVersion("limma")), "\n")
