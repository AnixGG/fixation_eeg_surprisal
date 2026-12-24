"""Profile likelihood for the crossed reader and sentence intercepts."""

import numpy as np
import pandas as pd
from scipy import linalg, optimize


class Sufficient:
    def __init__(self, n, sentence_counts, counts, reader_sums, sentence_sums, products):
        self.n = int(n)
        self.sentence_counts = np.asarray(sentence_counts, float)
        self.counts = np.asarray(counts, float)
        self.reader_counts = self.counts.sum(axis=1)
        self.reader_sums = np.asarray(reader_sums, float)
        self.sentence_sums = np.asarray(sentence_sums, float)
        self.products = np.asarray(products, float)
        self.n_readers = len(self.reader_counts)
        self.n_fixed = self.products.shape[0] - 1

    def evaluate(self, ratios, details=False):
        reader_ratio, sentence_ratio = np.asarray(ratios, float)
        invalid = None if details else (1e50, np.zeros(2))
        if min(reader_ratio, sentence_ratio) < 0:
            return invalid
        shrinkage = 1 / (1 + sentence_ratio * self.sentence_counts)
        weights = sentence_ratio * shrinkage
        reader_info = np.diag(self.reader_counts) - (self.counts * weights) @ self.counts.T
        system = np.eye(self.n_readers) + reader_ratio * reader_info

        try:
            factor = linalg.cho_factor(system, lower=True, check_finite=False)
            adjusted = self.reader_sums - (self.counts * weights) @ self.sentence_sums
            solution = linalg.cho_solve(factor, adjusted, check_finite=False)
            weighted_products = (
                self.products
                - (self.sentence_sums.T * weights) @ self.sentence_sums
                - reader_ratio * adjusted.T @ solution
            )
            weighted_products = (weighted_products + weighted_products.T) / 2
            information = weighted_products[: self.n_fixed, : self.n_fixed]
            cross_product = weighted_products[: self.n_fixed, self.n_fixed]
            beta = linalg.solve(information, cross_product, assume_a="pos", check_finite=False)
            sse = float(weighted_products[-1, -1] - cross_product @ beta)
            if sse <= 0:
                return invalid

            log_det = (
                np.log1p(sentence_ratio * self.sentence_counts).sum()
                + 2 * np.log(np.diag(factor[0])).sum()
            )
            objective = 0.5 * (np.log(sse / self.n) + log_det / self.n)

            reader_residual = adjusted[:, -1] - adjusted[:, : self.n_fixed] @ beta
            reader_score = linalg.cho_solve(factor, reader_residual, check_finite=False)
            sentence_residual = (
                self.sentence_sums[:, -1] - self.sentence_sums[:, : self.n_fixed] @ beta
            )
            sentence_score = shrinkage * (
                sentence_residual - reader_ratio * self.counts.T @ reader_score
            )

            reader_solution = linalg.cho_solve(factor, reader_info, check_finite=False)
            reader_trace = np.trace(reader_solution)
            weighted_counts = self.counts * shrinkage
            count_products = weighted_counts @ weighted_counts.T
            sentence_solution = linalg.cho_solve(factor, count_products, check_finite=False)
            sentence_trace = np.sum(self.sentence_counts * shrinkage)
            sentence_trace -= reader_ratio * np.trace(sentence_solution)

            reader_gradient = reader_trace - self.n / sse * (reader_score @ reader_score)
            sentence_gradient = sentence_trace - self.n / sse * (sentence_score @ sentence_score)
            gradient = 0.5 * np.array([reader_gradient, sentence_gradient]) / self.n
        except (linalg.LinAlgError, ValueError, FloatingPointError):
            return invalid
        if details:
            residual_var = sse / self.n
            return {
                "beta": beta,
                "sigma2": residual_var,
                "participant_var": reader_ratio * residual_var,
                "sentence_var": sentence_ratio * residual_var,
                "lambda": np.array([reader_ratio, sentence_ratio]),
                "log_likelihood": -0.5 * self.n * (np.log(2 * np.pi) + 1) - self.n * objective,
                "gradient_normalized": gradient,
                "GLS_information": information,
                "conditional_beta_cov": residual_var * linalg.inv(information),
                "profile_objective": objective,
            }
        return objective, gradient

    def fit(self, start=(0.01, 0.01)):
        solutions = []
        for initial in [np.asarray(start, float), np.array([0.0, 0.0]), np.array([0.1, 0.1])]:
            fit = optimize.minimize(
                self.evaluate,
                initial,
                method="L-BFGS-B",
                jac=True,
                bounds=[(0, None), (0, None)],
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 250, "maxls": 40},
            )
            solutions.append(fit)
        best = min(solutions, key=lambda fit: fit.fun)
        result = self.evaluate(best.x, details=True)
        if result is None:
            raise RuntimeError("Crossed ML profile failed")
        gradient = result["gradient_normalized"].copy()
        gradient[(best.x < 1e-10) & (gradient > 0)] = 0
        valid = bool(best.success or np.max(abs(gradient)) < 1e-6)
        if not valid:
            raise RuntimeError("Crossed ML not converged: " + str(best.message))
        return {
            **result,
            "converged": valid,
            "optimizer_message": str(best.message),
            "iterations": int(best.nit),
            "boundary_lambda": bool((best.x < 1e-8).any()),
        }


class ClusterCache:
    def __init__(self, data, matrix, response):
        readers = data["participant_id"].astype(str)
        sentences = data["sentence_id"].astype(str)
        self.participants = np.asarray(sorted(readers.unique()))
        self.items = np.asarray(sorted(sentences.unique()))
        sentence_codes = pd.Categorical(sentences, categories=self.items).codes

        n_readers = len(self.participants)
        n_sentences = len(self.items)
        values = np.ascontiguousarray(np.column_stack([matrix, response]))
        width = values.shape[1]
        self.counts = np.zeros((n_readers, n_sentences))
        self.reader_sums = np.zeros((n_readers, width))
        self.sentence_sums = np.zeros((n_readers, n_sentences, width))
        self.products = np.zeros((n_readers, width, width))
        self.n = np.zeros(n_readers, int)

        for i, reader in enumerate(self.participants):
            selected = readers.to_numpy() == reader
            rows = values[selected]
            codes = sentence_codes[selected]
            self.n[i] = len(rows)
            self.counts[i] = np.bincount(codes, minlength=n_sentences)
            self.reader_sums[i] = rows.sum(axis=0)
            self.products[i] = rows.T @ rows
            for j in range(width):
                sums = np.bincount(codes, weights=rows[:, j], minlength=n_sentences)
                self.sentence_sums[i, :, j] = sums

    def sufficient(self, draw=None):
        if draw is None:
            draw = np.arange(len(self.participants))
        counts = self.counts[draw]
        n = self.n[draw].sum()
        reader_sums = np.asfortranarray(self.reader_sums[draw])
        sentence_totals = self.sentence_sums[draw].sum(axis=0)
        sentence_sums = np.asfortranarray(sentence_totals)
        products = self.products[draw].sum(axis=0)
        return Sufficient(n, counts.sum(axis=0), counts, reader_sums, sentence_sums, products)

    def fit(self, draw=None, start=(0.01, 0.01)):
        stats = self.sufficient(draw)
        return stats.fit(start)
