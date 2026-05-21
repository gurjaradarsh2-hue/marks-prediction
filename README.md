# Student Marks Prediction System 🎓

A professionally designed, complete, production-ready Machine Learning web application built using Python, Streamlit, and Scikit-learn. The system allows educators and students to predict final exam scores based on daily study hours, class attendance rate, sleep schedule, previous academic performance, and completed assignments.

---

## 🚀 Key Features

* **Advanced Predictive Modeling**: Train, evaluate, and predict using multiple machine learning regression algorithms:
  * Linear Regression
  * Random Forest Regressor
  * Decision Tree Regressor
* **Interactive Frontend**: Modern slate and indigo theme layout built on top of Streamlit with fully responsive inputs.
* **Automatic Dataset Imputation & Importer**: Generates a realistic synthetic dataset (`500` samples) out-of-the-box, handles NaN and missing values dynamically, and lets users upload custom CSV files for custom model training.
* **Rich Diagnostic Charts**: Includes interactive data plots such as Study Hours vs. Marks with fitted trendlines, Feature Influence Weights bar charts, Correlation Heatmaps, and Algorithm performance comparison.
* **Academic Report Builder**: Allows users to download a beautifully formatted PDF report of the student's prediction, including inputs, final standing classifications, and model statistics.
* **Complete Reset Utilities**: Dynamic input state controls allowing users to reset parameters instantly in the dashboard interface.

---

## 🛠️ Tech Stack

* **Frontend**: Streamlit
* **Machine Learning**: Scikit-learn (LinearRegression, RandomForestRegressor, DecisionTreeRegressor)
* **Data Processing**: Pandas & NumPy
* **Data Visualization**: Matplotlib & Seaborn
* **Model Serialization**: Joblib
* **PDF Report Builder**: ReportLab

---

## 📂 Project Structure

```
student-marks-prediction-system/
├── .streamlit/
│   └── config.toml           # Theme & Server parameters for Streamlit
├── data/
│   └── (auto-generated)      # Output directory for data files
├── models/
│   └── (auto-generated)      # Serialized joblib binaries for trained models
├── src/
│   ├── __init__.py           # Declares Python package
│   ├── data_generator.py     # Data synthesis, cleaning, and sanitization
│   ├── model.py              # ML fitting, testing, and predict wrappers
│   └── utils.py              # Matplotlib visualizers and PDF builder
├── app.py                    # Streamlit main landing hub
├── requirements.txt          # Package dependencies lists
└── README.md                 # Setup & Deployment documentation
```

---

## 💻 Local Installation & Setup

Follow these steps to run the application locally on your computer:

### 1. Clone or Move to the Workspace Directory
Ensure you are operating within the project directory:
```bash
cd C:\Users\lenovo\.gemini\antigravity\scratch\student-marks-prediction-system
```

### 2. Configure a Virtual Environment
Create a clean environment sandbox:
* **Windows (PowerShell/CMD):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
* **macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install Package Dependencies
Install all required libraries specified in requirements:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
Fire up the local Streamlit developer server:
```bash
streamlit run app.py
```

The system will automatically generate a realistic synthetic dataset (`data/student_marks_dataset.csv`), train the default Linear Regression model on startup, and launch the web server. It will open automatically in your browser at `http://localhost:8501`.

---

## 🌍 Cloud Deployment Guides

This project is completely configured and deployment-ready for standard hosting platforms.

### 1. Streamlit Community Cloud (Recommended)
Streamlit Cloud links directly to your public GitHub repository.
1. Push the project code to a public GitHub repository.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **New app**, select your repository, branch, and set the entrypoint path to `app.py`.
4. Click **Deploy!** Streamlit Cloud will read `requirements.txt` and provision the container.

### 2. Render
Deploy as a Python Web Service on Render:
1. Create a new Web Service on Render and connect your repository.
2. Configure settings:
   * **Runtime**: `Python`
   * **Build Command**: `pip install -r requirements.txt`
   * **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
3. Click **Create Web Service**. Render will automatically allocate a dynamic port and host your app.

### 3. Railway
Deploy via Railway:
1. Link your GitHub account at [railway.app](https://railway.app/) and create a new project.
2. Link your repository.
3. Set your service's Start Command in the Railway settings dashboard:
   ```bash
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0
   ```
4. Railway will build and deploy the container automatically.
"# ML" 
