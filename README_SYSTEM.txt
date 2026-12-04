URBAN TRAFFIC CONDITION CLASSIFICATION SYSTEM

This dashboard uses the supplied Traffic_Cleaned.csv dataset and the trained
traffic_classification_model.joblib pipeline from the project ZIP.
The trained model is Logistic Regression, not Random Forest.

RUN IN VS CODE (Windows)
1. Extract this project folder.
2. Open the TrafficFlowClassification folder in VS Code.
3. Open Terminal > New Terminal.
4. Install dependencies:
   py -m pip install -r requirements.txt
5. Start the dashboard:
   py -m streamlit run app.py
6. Your browser will open the local dashboard. If it does not, open the URL
   printed in the terminal (usually http://localhost:8501).

FEATURES
- Enter vehicle counts, date day, day of week, and time.
- Classify the observation with the trained model.
- View predicted class and model confidence.
- View class probabilities and vehicle count chart.
- View test split accuracy, weighted F1-score, traffic distribution,
  confusion matrix, and Logistic Regression coefficient-based feature importance.
- Record classifications during the current session and export them as CSV.

NOTE
The road graphic is an illustrative simulation, not a live sensor feed.
The dataset contains vehicle counts and time/day fields; it does not contain
real-time sensor speed, GPS road segments, or live city road data.
Recorded observations are kept in the current Streamlit session only.
