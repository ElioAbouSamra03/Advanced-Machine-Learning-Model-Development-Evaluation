"""Builds report/Task3_Report.pdf from outputs/metrics.json and outputs/figures/.
Run after the notebook has been executed:  python build_report.py
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "outputs" / "figures"
M = json.loads((ROOT / "outputs" / "metrics.json").read_text())
OUT = ROOT / "report" / "Task3_Report.pdf"

BLUE = colors.HexColor("#257de0"); INK = colors.HexColor("#191919")
INK2 = colors.HexColor("#666666"); GRID = colors.HexColor("#e7e7e7"); HEAD = colors.HexColor("#eef5fe")

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5,
                      leading=14.5, textColor=INK, spaceAfter=6, alignment=TA_LEFT)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                    textColor=INK, spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12,
                    textColor=INK, spaceBefore=8, spaceAfter=4)
cap = ParagraphStyle("cap", parent=body, fontSize=9, textColor=INK2, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
B = lambda items: [story.append(Paragraph(i, bullet, bulletText="•")) for i in items]


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), cellb if (header and r == 0) else cell) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.5, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD))
    t.setStyle(TableStyle(st))
    story.append(t); story.append(Spacer(1, 8))


def fig(name, caption, width=16.5):
    from PIL import Image as PI
    w, h = PI.open(FIG / name).size
    img = Image(str(FIG / name), width=width * cm, height=width * cm * h / w)
    story.append(KeepTogether([img, Paragraph(caption, cap)]))


f3 = lambda x: f"{x:.3f}"
V, T = M["validation"], M["test"]
best = T["LightGBM (tuned)"]; lr = T["Logistic Regression"]

# ------------------------------------------------------------------ title
story += [Spacer(1, 2 * cm)]
P("Task 3 - Advanced Machine Learning Model Development &amp; Evaluation",
  ParagraphStyle("t", parent=h1, fontSize=20, leading=25))
P("Predicting term-deposit subscription from bank telemarketing data (UCI Bank Marketing)",
  ParagraphStyle("st", parent=body, fontSize=13, textColor=INK2, leading=17))
story.append(Spacer(1, 0.6 * cm))
P("Author: Elio &nbsp;&nbsp;|&nbsp;&nbsp; December 2026")
story.append(Spacer(1, 0.8 * cm))
P("<b>Summary.</b> A LightGBM model tuned with Bayesian optimisation ranks bank clients by their "
  f"likelihood of subscribing to a term deposit <i>before</i> they are called. On a held-out test set "
  f"of 6,177 clients it reaches <b>PR-AUC {f3(best['PR-AUC'])}</b> and <b>ROC-AUC {f3(best['ROC-AUC'])}</b> "
  f"(baseline logistic regression: {f3(lr['PR-AUC'])} / {f3(lr['ROC-AUC'])}). Calling the top 10% of "
  f"scored clients finds subscribers <b>{best['Lift@10%']:.1f}x</b> more often than random calling, and "
  "the top 20% contains about 64% of all subscribers. Predictions are driven mainly by the macro-economic "
  "context (employment, Euribor rate), the contact channel and the outcome of previous campaigns.")
story.append(PageBreak())

# ------------------------------------------------------------------ 1 problem
P("1. Problem statement", h1)
P("A Portuguese retail bank sells term deposits through outbound phone campaigns. Most calls fail: only "
  "11.3% of contacted clients subscribe. The goal is a <b>binary classifier</b> that, using only "
  "information available <i>before</i> the call, estimates the probability that a client subscribes "
  "(<font face='Courier'>y = 1</font>). The call centre can then call the most promising clients first, "
  "reducing cost and customer annoyance.")
P("Because the positive class is rare, the primary metric is <b>PR-AUC</b> (average precision), "
  "complemented by ROC-AUC, F1, precision, recall, Brier score and lift in the top 10%.")

# ------------------------------------------------------------------ 2 dataset
P("2. Dataset overview", h1)
table([["Item", "Details"],
       ["Name", "Bank Marketing - bank-additional-full.csv"],
       ["Source", "UCI Machine Learning Repository (Moro, Cortez &amp; Rita, 2014)"],
       ["URL", "https://archive.ics.uci.edu/dataset/222/bank+marketing"],
       ["Size", "41,188 records, 20 input features + binary target (after removing 12 duplicates: 41,176)"],
       ["Period", "May 2008 - November 2010, one Portuguese bank"],
       ["Feature groups", "Client profile (age, job, marital, education, default, housing, loan); "
        "current contact (contact type, month, day of week, number of calls); previous campaign "
        "(pdays, previous, poutcome); macro-economic indicators (employment variation rate, consumer "
        "price &amp; confidence indices, Euribor 3-month rate, number employed)"],
       ["Target", "y - client subscribed to a term deposit (yes = 11.3%)"]],
      [3.2 * cm, 13.3 * cm])
P("<b>Why this dataset:</b> it is a real business dataset well above the size requirement, mixes numeric "
  "and categorical data, contains genuine data-quality problems (hidden missing values, a sentinel value, "
  "duplicates, heavy-tailed counts, a leakage column) and a realistic class imbalance - so every step of "
  "the required workflow has real work to do. Full documentation is in <font face='Courier'>docs/DATASET.md</font>.")
fig("01_target_and_missing.png", "Figure 1 - Class balance and hidden missing values. No literal NaNs exist; "
    "missingness is encoded as 'unknown' or as pdays = 999.")

# ------------------------------------------------------------------ 3 method
P("3. Methodology", h1)
P("3.1 Data preparation", h2)
table([["Step", "Justification"],
       ["Remove 12 exact duplicates", "No new information; could appear in both train and test."],
       ["Drop <i>duration</i>", "Target leakage: call length is only known after the call (duration 0 means y = no). "
        "The dataset authors advise removing it for realistic models."],
       ["pdays = 999 to NaN + median imputation", "999 means 'never contacted', not 999 days. A separate "
        "<i>prev_contacted</i> flag keeps that information."],
       ["Keep 'unknown' as a category", "Missingness is informative (e.g. unknown default status subscribes "
        "less); imputing would invent values for up to 21% of rows."],
       ["default = 'yes' (3 rows) merged into 'unknown'", "Avoids a near-empty one-hot column."],
       ["Cap campaign &amp; previous at train 99th percentile", "Heavy right tails (campaign up to 56). Capping keeps "
        "the signal but limits extreme values. Older ages were kept - they are real retirees with a high "
        "subscription rate."],
       ["One-hot encoding", "All categoricals are nominal; unseen levels are ignored at inference."],
       ["Standard scaling (logistic regression only)", "L2-regularised LR is scale-sensitive; tree models are not."],
       ["Stratified 70/15/15 split", "Train 28,822 / validation 6,177 / test 6,177, each with 11.3% positives. "
        "Validation is used for model selection and threshold choice; test is used once."]],
      [5.2 * cm, 11.3 * cm])
P("All learnt steps (caps, group means, medians, scaler, encoder) live in one scikit-learn Pipeline, so they "
  "are fitted on training data only - including inside every cross-validation fold.")
fig("02_outliers.png", "Figure 2 - Outlier inspection. Dashed line = 99th percentile used as cap for campaign and previous.")

P("3.2 Feature engineering", h2)
table([["Feature", "Type", "Rationale"],
       ["prev_contacted", "domain flag", "Client reached in an earlier campaign (pdays != 999)"],
       ["prev_success", "domain flag", "Earlier campaign succeeded"],
       ["contact_intensity", "ratio / interaction", "Calls now / (previous contacts + 1)"],
       ["n_unknown", "statistical", "Count of unknown profile fields - how well the bank knows the client"],
       ["has_any_loan", "domain", "Housing or personal loan - less free cash"],
       ["age_group", "binned", "Life stage (&lt;25, 25-34, 35-49, 50-59, 60+); students and retirees convert most"],
       ["quarter", "time-based", "Calendar quarter of the contact month"],
       ["campaign_vs_job", "aggregated", "Calls relative to the training-set mean for the client's job"],
       ["euribor_x_employed", "interaction", "Euribor 3m x number employed / 1000 - joint economic state"],
       ["conf_price_ratio", "interaction", "Consumer confidence / consumer price index"]],
      [3.8 * cm, 3.2 * cm, 9.5 * cm])
fig("03_rate_by_category.png", "Figure 3 - Subscription rate by previous outcome, contact channel and month - "
    "the patterns that motivated several engineered features.")

P("3.3 Models", h2)
B(["<b>Baselines:</b> Logistic Regression (L2, C = 1.0, scaled inputs) and a Decision Tree "
   "(max_depth = 5, min_samples_leaf = 50 as pruning/regularisation).",
   "<b>Advanced:</b> Random Forest (400 trees, min_samples_leaf = 5, sqrt feature sampling), XGBoost "
   "(300 trees, lr 0.1, depth 6) and LightGBM (300 trees, lr 0.1, 31 leaves).",
   "<b>Training strategy:</b> fit on train, compare on validation with threshold-free metrics; the "
   "decision threshold is chosen on validation by maximising F1."])

P("3.4 Hyperparameter tuning", h2)
bp = M["best_params"]
P("LightGBM was tuned with <b>Bayesian optimisation (Optuna, TPE sampler, 50 trials)</b>, maximising mean "
  "PR-AUC over stratified 5-fold CV on the training split. The search covered tree size, learning rate, "
  "number of trees, row/column subsampling, L1/L2 penalties and positive-class weight. "
  f"CV PR-AUC improved from <b>{M['cv_pr_auc_before_tuning']:.3f}</b> (defaults) to "
  f"<b>{M['cv_pr_auc_after_tuning']:.3f}</b>. Best configuration: {bp['n_estimators']} trees, learning rate "
  f"{bp['learning_rate']:.3f}, {bp['num_leaves']} leaves, max depth {bp['max_depth']}, min_child_samples "
  f"{bp['min_child_samples']}, subsample {bp['subsample']:.2f}, colsample {bp['colsample_bytree']:.2f}, "
  f"L1 {bp['reg_alpha']:.2f}, L2 {bp['reg_lambda']:.3f}, scale_pos_weight {bp['scale_pos_weight']:.2f} - "
  "a slower, more heavily regularised model than the default.")
fig("05_tuning_history.png", "Figure 4 - Optimisation history; most of the gain arrives in the first ~5 trials.", 13)

# ------------------------------------------------------------------ 4 results
P("4. Results", h1)
rows = [["Model", "PR-AUC", "ROC-AUC", "Lift@10%", "Brier"]]
for k in ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "LightGBM", "LightGBM (tuned)"]:
    v = V[k]; rows.append([k, f3(v["PR-AUC"]), f3(v["ROC-AUC"]), f"{v['Lift@10%']:.2f}", f3(v["Brier"])])
P("<b>Validation set</b> (model selection):")
table(rows, [5.5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
rows = [["Model", "PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "Threshold"]]
for k in ["Logistic Regression", "Decision Tree", "LightGBM", "LightGBM (tuned)"]:
    v = T[k]; rows.append([k, f3(v["PR-AUC"]), f3(v["ROC-AUC"]), f3(v["F1"]), f3(v["Precision"]),
                           f3(v["Recall"]), f"{v['Threshold']:.2f}"])
P("<b>Test set</b> (final, thresholds chosen on validation):")
table(rows, [4.6 * cm, 2 * cm, 2 * cm, 1.8 * cm, 2.1 * cm, 1.8 * cm, 2.2 * cm])
P("Tuning lifted LightGBM above every other model on both splits. Gains over the baseline look modest in "
  "absolute terms (+0.03 PR-AUC) but are consistent across validation, CV and test. F1 is similar for all "
  "models once each gets its own threshold - the advantage of the tuned model is in <i>ranking</i>, which is "
  "what a call-priority list needs (best lift and gains).")
fig("06_model_comparison.png", "Figure 5 - Validation PR-AUC of all models.", 12)
fig("07_roc_pr_curves.png", "Figure 6 - ROC and precision-recall curves on the test set.")
fig("08_confusion_matrix.png", f"Figure 7 - Confusion matrix of the tuned LightGBM on the test set "
    f"(threshold {best['Threshold']:.2f}): {best['Recall']:.0%} of subscribers found with {best['Precision']:.0%} precision.", 8.5)
fig("09_threshold_tradeoff.png", "Figure 8 - Precision, recall and F1 as the threshold moves; a business can "
    "pick a lower threshold to reach more subscribers at lower precision.", 13)
fig("15_cumulative_gains.png", "Figure 9 - Cumulative gains: calling the top 20% of scored clients reaches 64% of subscribers.", 11)
fig("10_calibration.png", "Figure 10 - Calibration. The tuned model over-estimates probabilities "
    "(effect of scale_pos_weight); rankings are unaffected.", 10)

P("4.1 Impact of feature engineering", h2)
ab = M["ablation"]
P(f"With identical settings, adding the 10 engineered features changed 5-fold CV PR-AUC from "
  f"{ab['LightGBM (tuned)']['without engineered']:.4f} to {ab['LightGBM (tuned)']['with engineered']:.4f} for "
  f"LightGBM and from {ab['Logistic Regression']['without engineered']:.4f} to "
  f"{ab['Logistic Regression']['with engineered']:.4f} for logistic regression. The gain is positive but "
  "smaller than one CV standard deviation (~0.025): the raw columns already carry most of the signal, and "
  "gradient-boosted trees discover interactions such as Euribor x employment on their own. The features are "
  "still useful - <i>euribor_x_employed</i>, <i>campaign_vs_job</i>, <i>prev_contacted</i>, "
  "<i>conf_price_ratio</i> and <i>quarter</i> all appear in the top 15 SHAP features - and they make the model "
  "easier to explain.")
fig("14_feature_ablation.png", "Figure 11 - Ablation: CV PR-AUC with and without engineered features "
    "(axis starts at 0.40 to make the difference visible).", 12)

# ------------------------------------------------------------------ 5 explainability
P("5. Explainability", h1)
P("Two complementary methods were used: <b>SHAP</b> (TreeExplainer) on the tuned LightGBM for direction and "
  "size of each feature's effect, and <b>permutation importance</b> on the original columns (drop in test "
  "PR-AUC when a column is shuffled) as a model-agnostic check. Both agree on the main drivers:")
B(["<b>Economic context dominates.</b> Low <i>nr_employed</i>, low <i>euribor3m</i> and negative "
   "<i>emp_var_rate</i> (the 2009-2010 downturn) push predictions strongly up. Clients locking in a "
   "deposit when other options pay little is a plausible explanation.",
   "<b>Contact channel.</b> Mobile (cellular) contacts convert far better than landline.",
   "<b>Previous success.</b> Clients reached before - especially with a successful outcome - are much "
   "more likely to subscribe again (<i>prev_contacted</i>, <i>poutcome</i>, <i>pdays</i>).",
   "<b>Call pressure hurts.</b> High <i>campaign_vs_job</i> / <i>campaign</i> lowers the score: repeated "
   "calls in one campaign signal reluctance.",
   "<b>Demographics matter little.</b> Job, marital status, education and loans have near-zero permutation importance."])
fig("11_shap_beeswarm.png", "Figure 12 - SHAP summary: each dot is one test client; colour = feature value, "
    "x = effect on the predicted log-odds.", 14)
fig("12_shap_importance.png", "Figure 13 - Global importance as mean |SHAP|.", 12)
fig("13_permutation_importance.png", "Figure 14 - Permutation importance on original columns (test set, 5 repeats).", 12)

# ------------------------------------------------------------------ 6 errors
P("6. Error analysis", h1)
c = M["confusion"]; sc = M["segments_contact"]; se = M["segments_euribor"]
P(f"On the test set the tuned model produced {c['TP']} true positives, {c['FP']} false positives, "
  f"{c['FN']} false negatives and {c['TN']:,} true negatives. Slicing the errors shows where it struggles:")
B([f"<b>New clients</b> (never contacted, 96% of rows): recall {sc['new client']['recall']:.0%}, precision "
   f"{sc['new client']['precision']:.0%}. <b>Previously contacted</b> clients: recall "
   f"{sc['contacted before']['recall']:.0%}. The model is excellent where history exists and weak where it does not.",
   f"<b>High Euribor periods (&gt; 4.5%)</b>: recall only {se['high >4.5']['recall']:.0%} "
   f"({se['high >4.5']['FN']} missed subscribers). The economic features say 'bad period', and nothing in "
   "the client profile is strong enough to override it - these misses are the main source of false negatives.",
   f"<b>Low Euribor periods (&lt; 1.5%)</b>: recall {se['low <1.5']['recall']:.0%} but most false positives "
   f"({se['low <1.5']['FP']}) - the model is optimistic about everyone in good periods.",
   "The most confident false positives are previously-successful clients contacted by mobile in low-rate "
   "months who still said no - indistinguishable from true positives with the available features."])
fig("16_error_segments.png", "Figure 15 - Recall and precision by contact history, Euribor level and job.")

P("6.1 Dataset limitations", h2)
B(["One bank, one country, 2008-2010: the macro features describe a single crisis period, so the model "
   "partly learns 'when' rather than 'who'.",
   "Few client attributes: no income, balance, product holdings or interaction history - the main reason "
   "PR-AUC plateaus near 0.47.",
   "Macro indicators are near-duplicates of each other (r &gt; 0.9), which splits importance across them.",
   "Rows are ordered in time but carry no year; a random split slightly overstates performance compared with "
   "a forward-in-time split."])
P("6.2 Deployment risks", h2)
B(["<b>Concept / data drift</b>: when interest rates or employment move outside the 2008-2010 range, the "
   "strongest features may extrapolate badly. Monitor input distributions and PR-AUC; retrain regularly.",
   "<b>Calibration</b>: the tuned model's probabilities are inflated; calibrate before using them for "
   "expected-value calculations.",
   "<b>Fairness</b>: age and job are used; check that targeting does not unfairly exclude or over-target "
   "groups such as retirees (who subscribe often but may be vulnerable to sales pressure).",
   "<b>Feedback loop</b>: once only high-score clients are called, future training data becomes biased; keep "
   "a small random-call control group."])

# ------------------------------------------------------------------ 7-9
P("7. Key findings", h1)
B([f"Tuned LightGBM: test PR-AUC {f3(best['PR-AUC'])}, ROC-AUC {f3(best['ROC-AUC'])}, lift {best['Lift@10%']:.1f}x "
   "in the top decile - a clear improvement over the logistic regression and decision tree baselines.",
   "Bayesian optimisation gave the largest single improvement (+0.025 CV PR-AUC); engineered features added "
   "a smaller but consistent gain.",
   "When to call (economic climate), how to call (mobile) and who was reached before matter far more than "
   "who the client is.",
   "Removing the leaking <i>duration</i> column is essential for an honest model."])
P("8. Challenges", h1)
B(["Hidden missing values (strings and sentinels rather than NaN) had to be found and handled deliberately.",
   "Target leakage from <i>duration</i>, and avoiding leakage from group statistics and scalers (solved with one Pipeline).",
   "Class imbalance: accuracy is meaningless; PR-AUC, stratification and a tuned threshold were required.",
   "Correlated macro features complicate interpretation; SHAP and permutation importance were combined."])
P("9. Future improvements", h1)
B(["Time-ordered train/validation/test split and walk-forward evaluation.",
   "Probability calibration (isotonic / Platt) and a cost-sensitive threshold (cost per call vs. deposit value).",
   "CatBoost with native categorical handling; stacking logistic regression with boosting.",
   "Uplift modelling to target clients whose decision is actually changed by a call.",
   "Richer client data (balances, products, past interactions) and monitoring dashboards for drift."])
P("Reproducibility", h2)
P("All code is in <font face='Courier'>src/</font> and <font face='Courier'>notebooks/Task3_Bank_Marketing_ML.ipynb</font>; "
  "random seed 42; libraries in <font face='Courier'>requirements.txt</font>. The trained pipeline is saved in "
  "<font face='Courier'>outputs/models/</font> and all metrics in <font face='Courier'>outputs/metrics.json</font>.")


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(INK2)
    c.drawString(2 * cm, 1.2 * cm, "Task 3 - Bank Marketing ML")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()


OUT.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm, title="Task 3 - Bank Marketing ML Report",
                  author="Elio").build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", OUT)
