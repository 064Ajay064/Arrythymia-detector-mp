# Advanced ECG Arrhythmia Detection System

A comprehensive AI-powered system for real-time ECG monitoring, arrhythmia detection, and clinical-grade reporting. This project combines a robust Python backend (Flask + TensorFlow/Keras) with a modern React frontend (Vite + Tailwind CSS).

## 🚀 Features

-   **Real-time Monitoring**: Visualize ECG signals in real-time (via Hardware Serial or Simulation).
-   **AI Arrhythmia Detection**: Detects various arrhythmia classes/severities using a trained Deep Learning model.
-   **Comprehensive Reporting**: Generate detailed PDF and Web reports with heatmaps, beat analysis, and clinical summaries.
-   **Image Digitization**: Upload ECG images (PNG/JPG) to digitize and analyze them.
-   **Interactive Dashboard**: Zoomable ECG graphs, event logs, and live status indicators.
-   **Dual Operation Modes**: 
    -   **CLI Menu**: For training, testing, and batch processing.
    -   **Web Interface**: For user-friendly visualization and interaction.

## 🛠️ Tech Stack

-   **Backend**: Python, Flask, TensorFlow/Keras, NumPy, Scikit-learn.
-   **Frontend**: React, TypeScript, Vite, Tailwind CSS, Recharts.
-   **Data**: MIT-BIH Arrhythmia Database (supported).

## 📋 Prerequisites

Ensure you have the following installed:
-   **Python 3.8+**
-   **Node.js 16+** & **npm**

## ⚙️ Installation Guide

### 1. Clone the Repository
```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Backend Setup
Create a virtual environment and install dependencies.

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install Dependencies
pip install flask flask-cors numpy scikit-learn tensorflow opencv-python pyserial matplotlib pandas
```
*Note: If you have a `requirements.txt`, use `pip install -r requirements.txt` instead.*

### 3. Frontend Setup
Install the Node.js dependencies.

```bash
# Install dependencies (from root directory)
npm install
```

## ▶️ How to Run

The easiest way to run the full system is through the main entry script.

1.  **Activate your Python environment** (if not already active):
    ```bash
    .\venv\Scripts\activate
    ```

2.  **Run the Main Script**:
    ```bash
    python main.py
    ```

3.  **Choose Option 8** from the menu:
    ```
    8. Start API server (Flask)
    ```
    This option will:
    -   Start the Flask Backend on `http://localhost:5000`
    -   Automatically attempt to start the React Frontend on `http://localhost:5173`
    -   Open your default browser to the dashboard.

### Manual Frontend Start (if auto-launch fails)
If the frontend doesn't start automatically, open a new terminal:
```bash
npm run dev
```

## 🧠 Usage Modes

The `main.py` menu offers several powerful tools:

-   **1. Train New Model**: Retrain the AI model using the dataset in `mitdb/`.
-   **2. Test Existing Model**: Run benchmarks on the test set.
-   **3. Real-time Monitoring (Demo)**: Simulates a live ECG feed in the console.
-   **6. Comprehesive Web Report**: Generates a static web report from a specific record or file.
-   **7. Live Visualization**: A standalone Python-based GUI plotter (matplotlib).
-   **8. Start API Server**: **Recommended**. Launches the full web application.

## 📂 Project Structure

-   `main.py`: Entry point for the application.
-   `system_core.py`: Core AI logic, ModelTrainer, and ArrhythmiaPredictor classes.
-   `live_ecg_service.py`: Handles serial communication and data buffering.
-   `frontend/`: Source code for the React application.
    -   `components/`: Reusable UI components.
    -   `App.tsx`: Main frontend logic.
-   `mitdb/`: Directory for MIT-BIH database records.
-   `arrhythmia_model.keras`: The trained AI model file.

## ⚠️ Troubleshooting

-   **Flask not available**: Ensure you installed Flask (`pip install flask`).
-   **Model not found**: Run **Option 1** in the menu to train the model first.
-   **Frontend connection error**: Ensure the backend is running on port 5000.
-   **Serial Port Error**: If connecting hardware, check the COM port in the live monitoring settings.

## 🤝 Contributing
Feel free to open issues or submit pull requests for improvements!
