"""Q7. Model Evaluation using R2 Score."""

from q20_helpers import build_ford_regression_pipeline, r2_score_manual


pipeline = build_ford_regression_pipeline()
r2 = r2_score_manual(pipeline["y_test"], pipeline["y_pred"])

print("R2 Score:", round(r2, 4))
if r2 >= 0.80:
    interpretation = "The model explains most of the price variation and performs well."
elif r2 >= 0.60:
    interpretation = "The model gives a reasonable prediction but can still be improved."
else:
    interpretation = "The model performance is weak and needs better features or another model."

print("Interpretation:", interpretation)
