# Decisions and changes from the original notebook

Original: <https://www.kaggle.com/code/karnikakapoor/spam-or-ham-sms-classifier>
by Karnika Kapoor.

- The evaluation loop computed accuracy with a leftover variable `model`, so
  all four rows showed the accuracy of one model (SVC). Each model is now
  scored with its own predictions.
- TF-IDF was fitted on all messages before the split (data leakage). It is now
  fitted on the training data only.
- RandomForest had no `random_state`, so results changed between runs.
- `plot_confusion_matrix` no longer exists in current scikit-learn.
- NLTK tokenizing, stop words and lemmatizing were replaced by the scikit-learn
  English stop word list, to avoid unpinned NLTK downloads. Scores are therefore
  not directly comparable with the original.
- The split is stratified and repeated with five seeds.
