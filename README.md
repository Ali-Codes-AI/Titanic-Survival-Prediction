# Titanic Survival Predictor

I built this to predict whether a Titanic passenger would have survived, using the Kaggle Titanic dataset. The model is trained in a Jupyter notebook, and a small Streamlit app lets you enter a passenger's details and see the result with a survival probability.

## What's in here

- `Titanic_Survival.ipynb` covers data exploration, preprocessing, model training and comparison, and the Kaggle submission file.
- `app.py` is the Streamlit app.

## Models

I compared Logistic Regression, Decision Tree, Random Forest, XGBoost and a soft voting ensemble (Logistic Regression + XGBoost).

The final model is Logistic Regression, retrained on the full training data. Missing numbers are filled with the median. Missing categories are filled with the most common value and then one-hot encoded.

## Running it

You'll need Python (I used 3.11).

1. Install the libraries:

   ```bash
   pip install streamlit pandas scikit-learn xgboost matplotlib seaborn joblib jupyter
   ```

2. Download `train.csv` and `test.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic) and put them in the project folder.

3. Run all the cells in the notebook.

4. The app loads `titanic_model.pkl`, which the notebook doesn't save on its own. Run this once in a new cell at the end:

   '''python
   import joblib
   joblib.dump(final_model, "titanic_model.pkl")
   '''

5. Start the app:

   '''bash
   streamlit run app.py
   '''

   # Titanic Survival Predictor

**Live App:** [Yahan try karein](https://your-app-link.streamlit.app)
