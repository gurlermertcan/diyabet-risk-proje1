import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve


class Plots:
    @staticmethod
    def plot_missing(clean):
        fig, ax = plt.subplots(figsize=(9, 4))
        clean.isna().mean().nlargest(5).plot.bar(ax=ax)
        ax.set(
            xlabel="Alan",
            ylabel="Eksik kayıt oranı (0–1)",
            title="Özel kodlar çözüldükten sonra eksiklik",
        )
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_score_errors(scores, title, order=None, labels=None):
        summary = scores.groupby("model").AP.agg(["mean", "std"])
        if order is not None:
            summary = summary.loc[order]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.errorbar(range(len(summary)), summary["mean"], yerr=summary["std"], fmt="o", capsize=5)
        ax.set(
            xticks=range(len(summary)),
            xticklabels=labels or summary.index,
            xlabel="Deney",
            ylabel="Average precision (0–1)",
            title=title,
        )
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_model_boxes(scores, names):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.boxplot([scores.loc[scores.model.eq(name), "AP"] for name in names], tick_labels=names)
        ax.tick_params(axis="x", labelrotation=25)
        ax.set(
            xlabel="Yöntem", ylabel="Average precision (0–1)", title="Aynı gruplu 3 kat × 2 tekrar"
        )
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_calibration(predictions):
        fig, ax = plt.subplots(figsize=(9, 4))
        for fold, part in predictions.groupby("fold"):
            fraction, mean = calibration_curve(
                part.target, part.probability, n_bins=8, strategy="quantile"
            )
            ax.plot(mean, fraction, "o-", alpha=0.45, label="Kat " + str(fold))
        ax.plot([0, 1], [0, 1], "k--")
        ax.legend(fontsize=7)
        ax.set(
            xlabel="Ortalama model olasılığı (0–1)",
            ylabel="Gözlenen etiket oranı (0–1)",
            title="Kat dışı kalibrasyon",
        )
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_threshold_tradeoff(predictions, selected_threshold):
        part = predictions.loc[predictions.fold.lt(3)]
        precision, recall, thresholds = precision_recall_curve(part.target, part.probability)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(thresholds, recall[:-1], label="Recall")
        ax.plot(thresholds, precision[:-1], label="Precision")
        ax.axvline(0.5, linestyle="--", color="gray", label="Etkin eşik: 0,50")
        ax.axvline(selected_threshold, linestyle=":", color="black", label="Yalnız karşılaştırma: geliştirme F1 maksimumu")
        ax.set(xlabel="Karar eşiği (0–1)", ylabel="Ölçüt değeri (0–1)",
               title="İlk tekrar geliştirme OOF: eşik ile precision/recall değişimi")
        ax.legend()
        fig.tight_layout()
        return fig
