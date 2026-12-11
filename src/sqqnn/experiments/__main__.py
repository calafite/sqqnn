# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_moons
from sklearn.model_selection import StratifiedKFold, train_test_split

from tracking.records import Hyperparameters, Model, RunMetrics, RunRecord
from tracking.tracker import ExperimentTracker
from training.pipeline import ClassificationPipeline, RegressionPipeline
from utils.search import GridSearch
from sqqnn.visualisation.styling import OutputFormatter
from sqqnn.visualisation.plots import Visualiser


class PipelineRunner(Protocol):
    def execute(
        self,
        config: Hyperparameters,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> RunRecord: ...


class Helpers:
    @staticmethod
    def get_xor_data() -> tuple[np.ndarray, np.ndarray]:
        x_mat: np.ndarray = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y_mat: np.ndarray = np.array([-1.0, 1.0, 1.0, -1.0])
        return x_mat, y_mat

    @staticmethod
    def get_sinc_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_train: np.ndarray = np.linspace(-15, 15, 800).reshape(-1, 1)
        y_train: np.ndarray = np.divide(
            np.sin(x_train), x_train, out=np.ones_like(x_train), where=x_train != 0
        ).flatten()

        x_test: np.ndarray = np.linspace(-15, 15, 100).reshape(-1, 1)
        y_test: np.ndarray = np.divide(
            np.sin(x_test), x_test, out=np.ones_like(x_test), where=x_test != 0
        ).flatten()

        return x_train, y_train, x_test, y_test

    @staticmethod
    def get_moons_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_raw, y_raw = make_moons(n_samples=1100, noise=0.07, random_state=3)

        assert isinstance(x_raw, np.ndarray)
        assert isinstance(y_raw, np.ndarray)

        y_trans: np.ndarray = np.where(y_raw == 0, -1.0, 1.0)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x_raw, y_trans, test_size=100, random_state=42
        )

        assert isinstance(x_tr, np.ndarray) and isinstance(x_te, np.ndarray)
        assert isinstance(y_tr, np.ndarray) and isinstance(y_te, np.ndarray)

        return x_tr, y_tr, x_te, y_te

    @staticmethod
    def get_spirals_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_samples: int = 800
        noise: float = 0.6

        theta1: np.ndarray = np.linspace(0, 3 * np.pi, n_samples // 2)
        x1: np.ndarray = np.column_stack(
            (theta1 * np.cos(theta1), theta1 * np.sin(theta1))
        )
        y1: np.ndarray = np.ones(n_samples // 2)

        theta2: np.ndarray = np.linspace(0, 3 * np.pi, n_samples // 2)
        x2: np.ndarray = np.column_stack(
            (-theta2 * np.cos(theta2), -theta2 * np.sin(theta2))
        )
        y2: np.ndarray = -np.ones(n_samples // 2)

        x_raw: np.ndarray = np.vstack((x1, x2))
        x_raw += np.random.default_rng(42).normal(scale=noise, size=x_raw.shape)

        y_raw: np.ndarray = np.concatenate((y1, y2))

        assert isinstance(x_raw, np.ndarray)
        assert isinstance(y_raw, np.ndarray)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x_raw, y_raw, test_size=0.2, random_state=42
        )

        assert isinstance(x_tr, np.ndarray) and isinstance(x_te, np.ndarray)
        assert isinstance(y_tr, np.ndarray) and isinstance(y_te, np.ndarray)

        return x_tr, y_tr, x_te, y_te

    @staticmethod
    def get_wbcd_data() -> tuple[np.ndarray, np.ndarray]:
        x_raw, y_labels = load_breast_cancer(return_X_y=True)

        assert isinstance(x_raw, np.ndarray)
        assert isinstance(y_labels, np.ndarray)

        y_raw: np.ndarray = np.where(y_labels == 0, -1.0, 1.0)

        return x_raw, y_raw

    @staticmethod
    def get_digits_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_raw, y_raw = load_digits(return_X_y=True)

        assert isinstance(x_raw, np.ndarray)
        assert isinstance(y_raw, np.ndarray)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x_raw, y_raw, test_size=0.2, random_state=42
        )

        assert isinstance(x_tr, np.ndarray) and isinstance(x_te, np.ndarray)
        assert isinstance(y_tr, np.ndarray) and isinstance(y_te, np.ndarray)

        return x_tr, y_tr, x_te, y_te


class Tester:
    def _run_search(
        self,
        title: str,
        pipeline: PipelineRunner,
        configs: Sequence[Hyperparameters],
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        maximise: bool,
    ) -> tuple[RunRecord, ExperimentTracker]:
        OutputFormatter.title(title)
        tracker = ExperimentTracker(maximise_metric=maximise)

        for config in configs:
            record: RunRecord = pipeline.execute(config, x_train, y_train, x_val, y_val)
            tracker.log_run(record)

            OutputFormatter.metric(
                f"Run [{config.basis.title()} (K={config.degree})]",
                record.metrics.primary_score,
                indent=12,
            )

        best_run: RunRecord | None = tracker.get_best_run()
        if best_run is None:
            raise RuntimeError("No configurations were successfully evaluated.")

        OutputFormatter.config("Best Degree", best_run.config.degree)

        if not maximise:
            OutputFormatter.config("Best Learning Rate", best_run.config.learning_rate)
            OutputFormatter.config("Best Epochs", best_run.config.epochs)

        OutputFormatter.config("Best Basis", best_run.config.basis.title())
        OutputFormatter.metric("Primary Score", best_run.metrics.primary_score)
        print()

        return best_run, tracker

    def _run_cv_search(
        self,
        title: str,
        pipeline: PipelineRunner,
        configs: Sequence[Hyperparameters],
        x_raw: np.ndarray,
        y_raw: np.ndarray,
        maximise: bool,
        n_splits: int = 10,
    ) -> ExperimentTracker:
        OutputFormatter.title(title)
        tracker = ExperimentTracker(maximise_metric=maximise)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        best_config: Hyperparameters | None = None
        best_score: float = -np.inf if maximise else np.inf
        best_score_std: float = 0.0
        best_metrics_summary: dict[str, tuple[float, float]] = {}

        for config in configs:
            fold_scores: list[float] = []
            fold_stats: list[dict[str, float]] = []
            last_model: Model | None = None

            for train_idx, val_idx in cv.split(x_raw, y_raw):
                x_tr, x_va = x_raw[train_idx], x_raw[val_idx]
                y_tr, y_va = y_raw[train_idx], y_raw[val_idx]

                record: RunRecord = pipeline.execute(config, x_tr, y_tr, x_va, y_va)
                fold_scores.append(record.metrics.primary_score)
                fold_stats.append(dict(record.metrics.additional_stats))
                last_model = record.model

            mean_score: float = float(np.mean(fold_scores))
            std_score: float = float(np.std(fold_scores))

            avg_stats = {
                k: float(np.mean([s[k] for s in fold_stats])) for k in fold_stats[0]
            }
            std_stats = {
                k: float(np.std([s[k] for s in fold_stats])) for k in fold_stats[0]
            }

            avg_metrics = RunMetrics(
                primary_score=mean_score, additional_stats=avg_stats
            )
            if last_model is not None:
                tracker.log_run(
                    RunRecord(config=config, metrics=avg_metrics, model=last_model)
                )

            OutputFormatter.metric(
                f"Run [{config.basis.title()} (K={config.degree})]",
                f"{mean_score:.4f} ± {std_score:.4f}",
                indent=12,
            )

            is_best: bool = (
                (mean_score > best_score) if maximise else (mean_score < best_score)
            )
            if is_best:
                best_score = mean_score
                best_score_std = std_score
                best_config = config
                best_metrics_summary = {
                    k: (avg_stats[k], std_stats[k]) for k in avg_stats
                }

        if best_config is None:
            raise RuntimeError("No configurations were successfully evaluated.")

        OutputFormatter.config("Best Degree", best_config.degree)

        if not maximise:
            OutputFormatter.config("Best Learning Rate", best_config.learning_rate)
            OutputFormatter.config("Best Epochs", best_config.epochs)

        OutputFormatter.config("Best Basis", best_config.basis.title())
        OutputFormatter.metric(
            "Primary Score (10-Fold CV)", f"{best_score:.4f} ± {best_score_std:.4f}"
        )

        for key, (mean_val, std_val) in best_metrics_summary.items():
            if key != "accuracy":
                OutputFormatter.metric(key.title(), f"{mean_val:.4f} ± {std_val:.4f}")

        print()
        return tracker

    def run_xor(self) -> None:
        x_data, y_data = Helpers.get_xor_data()
        configs = GridSearch.generate(degree=[1], epochs=[79], learning_rate=[0.05])

        best_run, _ = self._run_search(
            title="XOR GATE | REGRESSION",
            pipeline=RegressionPipeline(),
            configs=configs,
            x_train=x_data,
            y_train=y_data,
            x_val=x_data,
            y_val=y_data,
            maximise=False,
        )
        Visualiser.plot_convergence(best_run, title="XOR Convergence Over Time")

    def run_sinc(self) -> None:
        x_train, y_train, x_test, y_test = Helpers.get_sinc_data()
        configs = GridSearch.generate(
            degree=[1],
            epochs=[2000],
            learning_rate=[0.01],
            scale_x=[False],
        )

        best_run, _ = self._run_search(
            title="SINC FUNCTION | REGRESSION",
            pipeline=RegressionPipeline(),
            configs=configs,
            x_train=x_train,
            y_train=y_train,
            x_val=x_test,
            y_val=y_test,
            maximise=False,
        )

        Visualiser.plot_convergence(best_run, title="Sinc Convergence Over Time")

    def run_spirals(self) -> None:
        x_train, y_train, x_test, y_test = Helpers.get_spirals_data()

        configs = GridSearch.generate(
            degree=[4], basis=["standard", "fourier"], scale_x=[True]
        )

        best_run, _ = self._run_search(
            title="TWO SPIRALS | BASIS MAPPING",
            pipeline=ClassificationPipeline(),
            configs=configs,
            x_train=x_train,
            y_train=y_train,
            x_val=x_test,
            y_val=y_test,
            maximise=True,
        )
        Visualiser.plot_decision_boundary(
            best_run.model,
            x_test,
            y_test,
            title=f"Spirals: {best_run.config.basis.title()} Basis Boundary",
        )

    def run_moons(self) -> None:
        x_train, y_train, x_test, y_test = Helpers.get_moons_data()

        configs = GridSearch.generate(degree=[1, 2, 3, 4])

        best_run, tracker = self._run_search(
            title="TWO MOONS | CLASSIFICATION",
            pipeline=ClassificationPipeline(),
            configs=configs,
            x_train=x_train,
            y_train=y_train,
            x_val=x_test,
            y_val=y_test,
            maximise=True,
        )
        Visualiser.plot_hyperparameter_comparison(
            tracker.all_runs(), "degree", "Moons Dataset: Impact of Basis Degree"
        )
        Visualiser.plot_decision_boundary(
            best_run.model, x_test, y_test, title="Two Moons Decision Boundary"
        )

    def run_wbcd(self) -> None:
        x_raw, y_raw = Helpers.get_wbcd_data()
        configs = GridSearch.generate(degree=[1, 2, 3, 4], scale_x=[False])

        tracker = self._run_cv_search(
            title="WBCD | CLASSIFICATION (10-FOLD CV)",
            pipeline=ClassificationPipeline(),
            configs=configs,
            x_raw=x_raw,
            y_raw=y_raw,
            maximise=True,
            n_splits=10,
        )

        Visualiser.plot_hyperparameter_comparison(
            tracker.all_runs(), "degree", "WBCD: Impact of Basis Degree"
        )

    def run_digits(self) -> None:
        x_train, y_train, x_test, y_test = Helpers.get_digits_data()
        configs = GridSearch.generate(degree=[1, 2, 3], scale_x=[True])

        _, tracker = self._run_search(
            title="DIGITS | MULTI-CLASS CLASSIFICATION",
            pipeline=ClassificationPipeline(),
            configs=configs,
            x_train=x_train,
            y_train=y_train,
            x_val=x_test,
            y_val=y_test,
            maximise=True,
        )

        Visualiser.plot_hyperparameter_comparison(
            tracker.all_runs(), "degree", "Digits: Impact of Basis Degree"
        )

    def __call__(self) -> None:
        self.run_xor()
        self.run_sinc()
        self.run_spirals()
        self.run_moons()
        self.run_wbcd()
        self.run_digits()


if __name__ == "__main__":
    tester = Tester()
    tester()
