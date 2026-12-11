# 📝 Capstone Report Template

<div align="center" markdown>

[← Project 12: Capstone Classification Study](README.md) &nbsp;|&nbsp; [All Projects](../README.md)

</div>

Copy this file, replace every prompt in *italics* with your own writing, and delete the prompts. Aim for four to six pages, including tables. Every number in the report should come from your own runs of `study.py` (or your extended version), and someone else should be able to rerun them.

---

## 1. Question and context

*Who would use this model, and for what decision? (For the screening data: who gets sent for a follow-up test?) What happens when the model is wrong in each direction, and who bears that cost? State the question in one sentence a non-specialist could follow.*

## 2. Data

*Source (and licence, for a public dataset), number of records, the class and its balance, and each attribute in a short table: name, type, units, missing values. Report anything odd you found (identifiers, redundant attributes, suspicious values) and what you did about each.*

| Attribute | Type | Units / values | Missing | Notes |
|-----------|------|----------------|---------|-------|
| *…* | *numeric / nominal* | *…* | *…* | *…* |

## 3. Methods

*The models you compared and their settings, and why those settings (chosen in advance, or tuned with nested cross-validation, never on the test folds). The evaluation protocol: how many folds and repetitions, stratified or not, and the fact that imputation and scaling were fitted inside each training set. The metrics you report, and why each one matters for this question.*

## 4. Results

*The comparison table (mean ± standard deviation over folds) and the paired comparison against the best model. Then the threshold analysis: the threshold you recommend, the cost ratio behind it, and what it means in plain numbers (out of 100 people screened, how many are flagged, and how many cases are missed).*

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|----|-----|
| *…* | *…* | *…* | *…* | *…* | *…* |

## 5. Discussion

*Which model would you deploy, and why? Weigh performance against simplicity and explainability: if two models are within the noise of each other, say so and choose on other grounds. What did the models learn (odds ratios, tree splits), and does it make sense? Did anything surprise you, such as a weak model, an attribute that mattered more or less than expected, or a split that is probably noise?*

## 6. Limitations

*What could make these results wrong or not transfer: sample size, how the data were collected, synthetic data, a threshold chosen on the same predictions it is judged on, folds that overlap across repetitions, groups that are under-represented in the data.*

## 7. Ethics and deployment

*Who could be harmed by false negatives, and who by false positives? Could the model work worse for some groups (check performance by group if the data allow)? How would you monitor it after deployment, and what would make you retrain or withdraw it? Who should have the final say on a decision: the model or a person?*

## 8. Conclusion

*Three or four sentences: the answer to the question in Section 1, the model and threshold you recommend, and the single most important caveat.*

---

### Appendix: reproducing the results

*The exact commands you ran, the versions of Python and of the data file, and any changes you made to `study.py`.*

```text
python study.py demo --repeats 10
```
