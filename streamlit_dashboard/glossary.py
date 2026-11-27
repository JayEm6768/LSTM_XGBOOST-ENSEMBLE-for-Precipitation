"""Plain-language definitions for the Help page and for table column tooltips."""

# Grouped by heading on the Help page. term -> (meaning, how to read it)
GLOSSARY = {
    "The basics": {
        "Forecast": (
            "The model's estimate of how much rain will fall on a day, in inches.",
            "A forecast of 0.00 to 0.05 in means essentially a dry day.",
        ),
        "LSTM": (
            "One of the two forecasting models. It reads the past 70 days of rainfall in "
            "order, like reading a sentence, and learns patterns over time.",
            "Shown in blue everywhere on the site.",
        ),
        "XGBoost": (
            "The second forecasting model. It looks at the same 70 past days as a list of "
            "separate clues and combines many small decision rules.",
            "Shown in orange everywhere on the site.",
        ),
        "Ensemble": (
            "The final forecast. It blends the LSTM and XGBoost estimates using fixed weights "
            "that were decided during training.",
            "Shown in green. This is the number to use.",
        ),
        "Walk-forward check": (
            "A fairness test. For every past day in your file, the model forecasts it using "
            "only the 70 days before it, then the forecast is compared with what actually fell.",
            "It shows how the model would have done if you had used it on those days.",
        ),
        "Lead day": (
            "How many days ahead a forecast is for. Lead day 1 is tomorrow, lead day 7 is a "
            "week ahead.",
            "",
        ),
        "Inference only": (
            "The website only uses a model that was already trained. It never learns from or "
            "changes because of the file you upload.",
            "",
        ),
    },
    "How far off the forecast is (lower is better)": {
        "MAE": (
            "Mean absolute error. The typical size of a miss, in inches, ignoring whether "
            "the forecast was too high or too low.",
            "0.10 means the forecast is usually about a tenth of an inch away from what fell.",
        ),
        "RMSE": (
            "Root mean squared error. Like MAE, but large misses count much more than small "
            "ones, so a few bad storm days push it up.",
            "Always at least as large as MAE. A big gap between the two means a few large misses.",
        ),
        "MAPE": (
            "Mean absolute percentage error. The typical miss as a percentage of the rain that "
            "actually fell, counted only on days with at least 0.1 inch of rain.",
            "50% means the forecast is typically off by half of the actual amount.",
        ),
        "Bias": (
            "The average of forecast minus actual. Shows whether the model leans one way.",
            "Positive means it tends to forecast too much rain; negative, too little.",
        ),
    },
    "How well the forecast follows reality (higher is better)": {
        "R2": (
            "R squared. Compares the forecast with simply guessing the average rainfall every "
            "day. 1 is perfect, 0 is no better than that guess.",
            "Below zero means worse than always guessing the average. That is common for daily "
            "rainfall, because most days are dry and a few are very wet.",
        ),
        "Pearson r": (
            "Correlation. Whether the forecast goes up on wetter days and down on drier days, "
            "regardless of the exact amounts.",
            "1 is a perfect match in direction, 0 is no relationship.",
        ),
        "KGE": (
            "Kling-Gupta efficiency, a standard score in hydrology. Combines three checks: does "
            "the forecast move with reality, is its average level right, and does it vary as "
            "much as real rainfall.",
            "1 is perfect. Below about -0.41 is worse than using the average.",
        ),
        "Willmott d": (
            "Index of agreement between forecast and actual, from 0 to 1.",
            "1 is perfect agreement. Unlike R2, it never goes below zero.",
        ),
        "MASE": (
            "Mean absolute scaled error. The model's error divided by the error of simply "
            "saying tomorrow will be like today.",
            "Below 1 means the model beats that simple rule.",
        ),
        "Skill score": (
            "How much better the model is than a simple forecast that needs no model at all.",
            "0 means no better than the simple forecast, above 0 is better, below 0 is worse.",
        ),
    },
    "Forecasts that need no model (used for comparison)": {
        "Persistence": (
            "Assumes tomorrow's rain equals today's.",
            "A common simple weather forecast.",
        ),
        "Climatology": (
            "Always forecasts the average rainfall of the history before the scored period.",
            "",
        ),
        "Always zero": (
            "Always forecasts no rain.",
            "Hard to beat on MAE when most days are dry, which is why it is worth checking.",
        ),
    },
    "Treating the forecast as a rain warning": {
        "Threshold": (
            "The rainfall amount that counts as a rain event, for example more than 0.5 inch.",
            "",
        ),
        "POD": (
            "Probability of detection. Of the days it actually rained above the threshold, the "
            "share the forecast flagged.",
            "Higher is better. 1 means no rain event was missed.",
        ),
        "FAR": (
            "False alarm ratio. Of the days the forecast flagged rain, the share where it did "
            "not actually rain that much.",
            "Lower is better. 0 means no false alarms.",
        ),
        "CSI": (
            "Critical success index. Hits divided by hits plus misses plus false alarms.",
            "Higher is better, from 0 to 1.",
        ),
        "HSS": (
            "Heidke skill score. How much better the warnings are than random chance.",
            "0 is no better than chance, 1 is perfect.",
        ),
        "AUC": (
            "Area under the curve. How well the forecast ranks wetter days above drier ones.",
            "0.5 is a coin toss, 1 is perfect ranking.",
        ),
    },
    "Model details": {
        "Ensemble weights": (
            "How much each model counts in the final forecast. Set during training from how "
            "accurate each model was, and never changed here.",
            "",
        ),
        "Box-Cox transform": (
            "A mathematical step that makes rainfall data, which has many zeros and a few very "
            "large values, easier for the models to learn from. It is undone before results "
            "are shown, so every number you see is in inches.",
            "",
        ),
        "Cost effectiveness": (
            "Accuracy the ensemble gains over XGBoost alone, divided by the extra training "
            "time the LSTM costs.",
            "Above zero means the extra training time paid off.",
        ),
    },
}


def define(term: str) -> str:
    """Definition of a glossary term, or an empty string if it is unknown."""
    for group in GLOSSARY.values():
        if term in group:
            meaning, reading = group[term]
            return f"{meaning} {reading}".strip()
    return ""


# Column header -> tooltip. Keys match the column names used on the pages.
COLUMN_HELP = {
    "Date": "The calendar day this row is about.",
    "Lead day": define("Lead day"),
    "Actual": "The rainfall that actually fell that day, from your file, in inches.",
    "LSTM": "The LSTM model's estimate, in inches.",
    "XGBoost": "The XGBoost model's estimate, in inches.",
    "Ensemble": "The final blended forecast, in inches. This is the number to use.",
    "LSTM (in)": "The LSTM model's estimate, in inches.",
    "XGBoost (in)": "The XGBoost model's estimate, in inches.",
    "Ensemble (in)": "The final blended forecast, in inches. This is the number to use.",
    "Model": "Which forecast this row describes.",
    "Metric": "Which accuracy measure this row compares.",
    "Measure": "Which accuracy measure this row uses.",
    "RMSE": define("RMSE"),
    "MAE": define("MAE"),
    "MAPE (%)": define("MAPE"),
    "R2": define("R2"),
    "Bias": define("Bias"),
    "Residual sd": "How much the misses vary from day to day, in inches. Lower is steadier.",
    "Skew": "Whether the misses lean to one side. Strongly negative means the misses that "
    "happen are mostly large under-forecasts, usually on storm days.",
    "Kurtosis": "How often extreme misses happen compared with typical ones. Higher means a "
    "few very large misses.",
    "Pearson r": define("Pearson r"),
    "Explained variance": "The share of day-to-day ups and downs in rainfall the forecast "
    "accounts for. 1 is all of it.",
    "KGE": define("KGE"),
    "Willmott d": define("Willmott d"),
    "MASE": define("MASE"),
    "Best component": "The better of the LSTM and XGBoost scores on this measure.",
    "Ensemble beats it": "Whether the blended forecast does better than the best single model "
    "on this measure.",
    "Intensity": "Days grouped by how much rain actually fell.",
    "N": "Number of days in this group.",
    "Threshold (in)": define("Threshold"),
    "N events": "Number of days the actual rain was above the threshold.",
    "hits": "Rain days the forecast correctly flagged.",
    "false alarms": "Days the forecast flagged rain that did not come.",
    "misses": "Rain days the forecast did not flag.",
    "POD": define("POD"),
    "FAR": define("FAR"),
    "CSI": define("CSI"),
    "HSS": define("HSS"),
    "AUC": define("AUC"),
    "Reference forecast": "A simple forecast that needs no model, used as a yardstick.",
    "Persistence (yesterday)": "Skill against " + define("Persistence").lower(),
    "Climatology (history mean)": "Skill against a forecast that " + define("Climatology").lower(),
    "Always zero": "Skill against a forecast that " + define("Always zero").lower(),
    "Accuracy gained": "How much smaller the ensemble's error is than XGBoost alone. Positive "
    "means the ensemble is more accurate.",
    "Cost effectiveness": define("Cost effectiveness"),
    "XGB method": "How the XGBoost part of this lead day's forecast was produced.",
    "ENS RMSE": "Ensemble RMSE at this lead day. " + define("RMSE"),
    "ENS MAE": "Ensemble MAE at this lead day. " + define("MAE"),
    "ENS R2": "Ensemble R2 at this lead day. " + define("R2"),
    "ENS pred sd": "How much the ensemble forecast varies at this lead day, in inches.",
    "Persistence RMSE": "RMSE of the 'tomorrow equals today' forecast, for comparison.",
    "Train-mean RMSE": "RMSE of always forecasting the training-period average, for comparison.",
    "Stage": "A step of building the model.",
    "Seconds": "How long that step took.",
}
