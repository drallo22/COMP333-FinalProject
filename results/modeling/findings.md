# Modeling findings

## Task and inputs

The goal of the modeling step was to find a model that could classify if a collision caused an injury/death or not, while getting the highest possible f1 score for class 1 without overfitting the training data. Both LLMs were given the final pipeline and the selected training and validation datasets (59,891 and 12,834 rows respectively, with 284 features). The test set was kept separate and we allowed threshold tuning as well as the use of any ML library.

## ChatGPT recommendation and results

ChatGPT recommended CatBoost mainly because around 72% of our selected features were categorical or boolean, and it can learn non-linear interactions without having to one-hot encode all of them. It used Truncated SVD to visualize the data, both classes overlapped a lot but the 2 components only explained 12.40% of the variance.

It compared logistic regression, LightGBM and different CatBoost configurations. CatBoost with depth 4 and 400 trees had the highest validation f1 (0.6636), but the one with 200 trees had a very similar score (0.6615) and a smaller train-validation gap (0.0158 instead of 0.0217).

## Claude recommendation and results

Claude also recommended boosted trees and compared logistic regression, LightGBM, CatBoost and a blend of the last two. It went a bit further with feature engineering by adding vehicle counts, vehicle pair types, vulnerable road user flags, night/weekend indicators etc. It also removed 125 weather metadata columns since they didn't seem to contribute much to the predictions.

The blend had the best out-of-fold f1 (0.6712), but CatBoost alone had the best validation f1 (0.6662 compared to 0.6655 for the blend). Claude ended up recommending CatBoost alone with early stopping and a threshold selected using out-of-fold predictions.

## Comparison and whether using both helped

Both LLMs came to pretty much the same conclusion about the model to use, but their approach to finding the best configuration was different. ChatGPT focused more on comparing models and limiting their complexity while Claude tested additional feature engineering and used early stopping to determine the number of trees.

Using both helped us see that increasing the complexity of the model isn't necessarily going to give a better result, and that improving the features and the classification threshold can also have an impact on the f1 score. Both visualizations showed a lot of overlap between classes, but they don't prove that the original dataset cannot be separated linearly.

## Verification and validation

ChatGPT split the training set into 75% for fitting and 25% for threshold calibration, then evaluated on our validation set. Claude used 3-fold cross-validation on the training set for its initial experiments. In both cases the threshold was chosen without using the external validation labels, and neither LLM had access to our test set.

Both proposed a 5-fold implementation afterwards. ChatGPT syntax-checked its notebook but didn't run the full training, Claude ran a quick version that gave a validation f1 of 0.6597 and a gap of 0.009, and tested early stopping on 3 folds. The full 5-fold results still need to be verified on our side.

## Human corrections and rationale

I questioned ChatGPT's choice of 400 trees since the improvement in f1 was so small compared to the increase in the generalization gap. We agreed that 200 trees would be a better starting point, although this doesn't prove that the model with 400 trees is overfitting.

With Claude I asked to avoid LightGBM because of the overfitting seen in its experiments, and to use early stopping instead of continuing to add trees just because the loss was improving. Claude clarified that the loss in question was from a held-out fold, so a decrease in that loss isn't an indication of overfitting by itself.

## Measured effect (metric, split, baseline and delta where applicable)

The following scores are the reported results on the original validation set (positive-class f1), compared to our logistic regression baseline of 0.616687 at a threshold of 0.5.

| Model | Validation f1 | Delta from baseline | Train-val gap |
|---|---:|---:|---:|
| Logistic regression (baseline) | 0.6167 | — | — |
| ChatGPT CatBoost 4/200 | 0.6615 | +0.0448 | 0.0158 |
| ChatGPT CatBoost 4/400 | 0.6636 | +0.0469 | 0.0217 |
| Claude CatBoost | 0.6662 | +0.0495 | ~0.035 |
| Claude CatBoost + LightGBM | 0.6655 | +0.0488 | Not reported |

The 200-tree model only loses around 0.0021 in validation f1 compared to the 400-tree model. For that same 200-tree model, tuning the threshold from 0.5 to 0.34 increased its validation f1 from 0.5904 to 0.6615. Claude's CatBoost had a slightly higher f1 but used a different training procedure and additional features, so the difference can't be attributed to the model parameters alone.

## Selected implementation and limitations

For the modeling step I ended up using Claude's CatBoost implementation instead of the one generated by ChatGPT since it gave us a better f1 score. In the initial experiments Claude's CatBoost had a validation f1 of 0.6662 compared to 0.6615 for ChatGPT's 200-tree model. It also performed slightly better than the blend so there was no real need to use two models.

Claude's implementation includes additional feature engineering, the removal of 125 weather metadata columns and early stopping with 5-fold cross-validation. Instead of fixing the number of trees to 200, it determines the number of iterations based on the held-out logloss during each fold. The threshold is also selected using out-of-fold predictions and the train-validation gap is checked to see if the model is overfitting.

Even though we got a better result using Claude's code, we can't say that it generalizes better just based on the f1 score. The features were already selected before cross-validation and the validation set was used in previous steps of the pipeline. The exact results of our final run should be reported separately and the model still needs to be evaluated on the untouched test set before making a final conclusion.
