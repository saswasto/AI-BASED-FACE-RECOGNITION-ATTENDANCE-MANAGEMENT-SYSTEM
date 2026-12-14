# AI-Based Face Recognition Attendance Management System

An AI-powered Face Recognition Attendance Management System developed using Python and OpenCV. The system uses the **Local Binary Patterns Histograms (LBPH)** algorithm to recognize registered faces and automatically record attendance in an SQLite database.

##  Project Overview

The AI-Based Face Recognition Attendance Management System is designed to automate the traditional attendance process using facial recognition technology.

The system captures facial images through a webcam, detects and recognizes registered individuals, and records their attendance automatically. It helps reduce manual effort, save time, and improve attendance management efficiency.

##  Features

- **Face Detection:** Detects human faces using OpenCV.
- **Face Recognition:** Recognizes registered individuals using the LBPH algorithm.
- **Face Registration:** Allows new users to register their faces.
- **Automated Attendance:** Records attendance after successful face recognition.
- **Database Management:** Stores attendance records using SQLite3.
- **CSV Export:** Exports attendance records into CSV format.
- **Real-Time Recognition:** Performs face recognition through a webcam.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Face detection and recognition |
| NumPy | Numerical operations and array processing |
| SQLite3 | Database management |
| CSV | Attendance data export |
| LBPH | Face recognition algorithm |

## ⚙️ How It Works

1. **Face Registration:** Captures and stores facial images of users.
2. **Dataset Preparation:** Processes registered face images for training.
3. **Model Training:** Trains the LBPH face recognizer using the collected dataset.
4. **Face Recognition:** Captures real-time video through a webcam and identifies registered individuals.
5. **Attendance Recording:** Automatically stores recognized users' attendance with date and time.
6. **Data Export:** Attendance records can be exported as CSV files.

##  Project Structure

```text
AI-Based-Face-Recognition-Attendance/
│
├── dataset/                  # Registered face images
├── trainer/                  # Trained LBPH model
├── attendance/               # Attendance records
│
├── main.py                   # Main application
├── face_register.py          # Face registration module
├── train.py                  # Model training module
├── face_recognition.py        # Face recognition module
├── attendance.py              # Attendance management
│
├── attendance.db              # SQLite database
├── requirements.txt           # Project dependencies
├── .gitignore                 # Git ignored files
└── README.md                  # Project documentation
```

*Note: Adjust the filenames and folders above to match your actual project structure.*

##  Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Based-Face-Recognition-Attendance.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Based-Face-Recognition-Attendance
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python main.py
```

##  Requirements

- Python 3.x
- OpenCV
- NumPy
- SQLite3
- CSV

Install the required Python libraries:

```bash
pip install opencv-contrib-python numpy
```

SQLite3 and CSV are included in Python's standard library.

## Recognition Algorithm: LBPH

The system uses the **Local Binary Patterns Histograms (LBPH)** algorithm for face recognition.

LBPH works by analyzing local texture patterns in facial images and generating histograms that help distinguish between different individuals.

**Advantages of LBPH:**
- Suitable for small-scale face recognition applications.
- Works with grayscale facial images.
- Relatively lightweight and computationally efficient.
- Can be used for real-time face recognition applications.

## Future Improvements

- Integration with a web-based attendance dashboard.
- Admin login and authentication.
- Attendance reports with graphical visualization.
- Email notifications for attendance.
- Improved recognition accuracy under different lighting conditions.
- Integration with cloud-based database systems.

## Privacy and Security

Facial images and attendance records should be stored securely. Access to facial datasets and attendance information should be restricted to authorized users.
