# ============================================================
# AI-BASED FACE RECOGNITION ATTENDANCE MANAGEMENT SYSTEM
# Language: Python
# Libraries: OpenCV, NumPy, SQLite3, CSV
# Recognition Algorithm: LBPH
# ============================================================

import cv2
import numpy as np
import sqlite3
import os
import csv
import time

from datetime import datetime


# ============================================================
# SECTION 1: PROJECT CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "faces")
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

DATABASE_PATH = os.path.join(
    DATABASE_DIR, "attendance.db"
)

TRAINER_PATH = os.path.join(
    TRAINER_DIR, "trainer.yml"
)

FACE_CASCADE = cv2.data.haarcascades + (
    "haarcascade_frontalface_default.xml"
)

# Number of face samples collected during registration.
SAMPLE_COUNT = 50

# Lower LBPH confidence values indicate better matches.
CONFIDENCE_THRESHOLD = 65

# Minimum time between repeated recognition attempts.
RECOGNITION_COOLDOWN = 3

  
# ============================================================
# SECTION 2: CREATE PROJECT DIRECTORIES
# ============================================================

def create_directories():

    directories = [
        DATABASE_DIR,
        DATASET_DIR,
        TRAINER_DIR,
        REPORT_DIR
    ]

    for directory in directories:

        if not os.path.exists(directory):

            os.makedirs(directory)

            print("Created:", directory)


# ============================================================
# SECTION 3: DATABASE MANAGEMENT CLASS
# ============================================================

class DatabaseManager:

    def __init__(self):

        self.database_path = DATABASE_PATH

        self.create_tables()


    # --------------------------------------------------------
    # Establish database connection
    # --------------------------------------------------------

    def connect(self):

        connection = sqlite3.connect(
            self.database_path
        )

        connection.execute("PRAGMA foreign_keys = ON")

        return connection


    # --------------------------------------------------------
    # Create database tables
    # --------------------------------------------------------

    def create_tables(self):

        connection = self.connect()

        cursor = connection.cursor()

        # Student information table.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                student_name TEXT NOT NULL,

                roll_number TEXT UNIQUE NOT NULL,

                department TEXT,

                created_at TEXT

            )
        """)

        # Attendance information table.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                student_id INTEGER,

                attendance_date TEXT,

                attendance_time TEXT,

                status TEXT DEFAULT 'Present',

                FOREIGN KEY(student_id)
                REFERENCES students(id),

                UNIQUE(student_id, attendance_date)

            )
        """)

        connection.commit()

        connection.close()


    # --------------------------------------------------------
    # Register a new student
    # --------------------------------------------------------

    def register_student(
        self,
        name,
        roll_number,
        department
    ):

        connection = self.connect()

        cursor = connection.cursor()

        try:

            cursor.execute("""
                INSERT INTO students (
                    student_name,
                    roll_number,
                    department,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                name,
                roll_number,
                department,
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            ))

            student_id = cursor.lastrowid

            connection.commit()

            return student_id

        except sqlite3.IntegrityError:

            print("Error: Roll number already exists.")

            return None

        finally:

            connection.close()


    # --------------------------------------------------------
    # Retrieve all registered students
    # --------------------------------------------------------

    def get_students(self):

        connection = self.connect()

        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, student_name, roll_number,
                   department
            FROM students
            ORDER BY id
        """)

        students = cursor.fetchall()

        connection.close()

        return students


    # --------------------------------------------------------
    # Retrieve student using database ID
    # --------------------------------------------------------

    def get_student(self, student_id):

        connection = self.connect()

        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, student_name, roll_number,
                   department
            FROM students
            WHERE id = ?
        """, (student_id,))

        student = cursor.fetchone()

        connection.close()

        return student


    # --------------------------------------------------------
    # Record attendance
    # --------------------------------------------------------

    def mark_attendance(self, student_id):

        connection = self.connect()

        cursor = connection.cursor()

        current_date = datetime.now().strftime(
            "%Y-%m-%d"
        )

        current_time = datetime.now().strftime(
            "%H:%M:%S"
        )

        try:

            cursor.execute("""
                INSERT INTO attendance (
                    student_id,
                    attendance_date,
                    attendance_time,
                    status
                )
                VALUES (?, ?, ?, ?)
            """, (
                student_id,
                current_date,
                current_time,
                "Present"
            ))

            connection.commit()

            print("Attendance successfully recorded.")

            return True

        except sqlite3.IntegrityError:

            print("Attendance already marked today.")

            return False

        finally:

            connection.close()


    # --------------------------------------------------------
    # Retrieve attendance records
    # --------------------------------------------------------

    def get_attendance(self):

        connection = self.connect()

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                students.student_name,
                students.roll_number,
                attendance.attendance_date,
                attendance.attendance_time,
                attendance.status

            FROM attendance

            JOIN students
            ON students.id = attendance.student_id

            ORDER BY attendance.attendance_date DESC,
                     attendance.attendance_time DESC
        """)

        records = cursor.fetchall()

        connection.close()

        return records


    # --------------------------------------------------------
    # Get attendance summary for a particular student
    # --------------------------------------------------------

    def attendance_summary(self, student_id):

        connection = self.connect()

        cursor = connection.cursor()

        cursor.execute("""
            SELECT COUNT(*)
            FROM attendance
            WHERE student_id = ?
        """, (student_id,))

        result = cursor.fetchone()

        connection.close()

        return result[0]


# ============================================================
# SECTION 4: FACE RECOGNITION CLASS
# ============================================================

class FaceRecognition:

    def __init__(self):

        # Load Haar Cascade face detector.
        self.face_detector = cv2.CascadeClassifier(
            FACE_CASCADE
        )

        if self.face_detector.empty():

            raise RuntimeError(
                "Unable to load Haar Cascade."
            )

        # Initialize LBPH face recognizer.
        self.recognizer = (
            cv2.face.LBPHFaceRecognizer_create()
        )

        self.model_available = False

        self.load_model()


    # --------------------------------------------------------
    # Load previously trained recognition model
    # --------------------------------------------------------

    def load_model(self):

        if os.path.exists(TRAINER_PATH):

            self.recognizer.read(TRAINER_PATH)

            self.model_available = True

            print("Face recognition model loaded.")


    # --------------------------------------------------------
    # Detect faces from an image
    # --------------------------------------------------------

    def detect_faces(self, gray_image):

        faces = self.face_detector.detectMultiScale(
            gray_image,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        return faces


    # --------------------------------------------------------
    # Capture face samples for student registration
    # --------------------------------------------------------

    def capture_faces(self, student_id):

        student_folder = os.path.join(
            DATASET_DIR,
            str(student_id)
        )

        os.makedirs(
            student_folder,
            exist_ok=True
        )

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():

            print("Unable to access webcam.")

            return False

        sample_number = 0

        print("\nStarting face registration...")

        print("Look directly at the camera.")

        print("Press Q to cancel registration.")

        try:

            while sample_number < SAMPLE_COUNT:

                success, frame = camera.read()

                if not success:

                    print("Unable to read webcam frame.")

                    break

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = self.detect_faces(gray)

                # Capture only when exactly one face is visible.
                if len(faces) == 1:

                    x, y, w, h = faces[0]

                    face_image = gray[
                        y:y+h,
                        x:x+w
                    ]

                    sample_number += 1

                    image_path = os.path.join(
                        student_folder,
                        f"{sample_number}.jpg"
                    )

                    cv2.imwrite(
                        image_path,
                        face_image
                    )

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x+w, y+h),
                        (0, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "Show exactly one face",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.putText(
                    frame,
                    f"Samples: {sample_number}/{SAMPLE_COUNT}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.imshow(
                    "Student Face Registration",
                    frame
                )

                key = cv2.waitKey(100) & 0xFF

                if key == ord("q"):

                    break

        finally:

            camera.release()

            cv2.destroyAllWindows()

        if sample_number == SAMPLE_COUNT:

            print("Face samples collected successfully.")

            return True

        print("Registration cancelled or incomplete.")

        return False


    # --------------------------------------------------------
    # Train the LBPH face recognition model
    # --------------------------------------------------------

    def train_model(self):

        faces = []

        labels = []

        # Read every registered student's folder.
        for student_folder in os.listdir(DATASET_DIR):

            folder_path = os.path.join(
                DATASET_DIR,
                student_folder
            )

            if not os.path.isdir(folder_path):

                continue

            try:

                student_id = int(student_folder)

            except ValueError:

                continue

            # Read every face image.
            for filename in os.listdir(folder_path):

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):

                    continue

                image_path = os.path.join(
                    folder_path,
                    filename
                )

                image = cv2.imread(
                    image_path,
                    cv2.IMREAD_GRAYSCALE
                )

                if image is None:

                    continue

                # Normalize face dimensions.
                image = cv2.resize(
                    image,
                    (200, 200)
                )

                faces.append(image)

                labels.append(student_id)

        if len(faces) == 0:

            print("No face samples available.")

            return False

        # Train the LBPH model.
        self.recognizer.train(
            faces,
            np.array(labels, dtype=np.int32)
        )

        # Save the trained model.
        self.recognizer.save(TRAINER_PATH)

        self.model_available = True

        print("\nModel training completed.")

        print("Total training images:", len(faces))

        return True


    # --------------------------------------------------------
    # Recognize a face
    # --------------------------------------------------------

    def recognize_face(self, face_image):

        if not self.model_available:

            return None, None

        resized_face = cv2.resize(
            face_image,
            (200, 200)
        )

        label, confidence = self.recognizer.predict(
            resized_face
        )

        if confidence <= CONFIDENCE_THRESHOLD:

            return label, confidence

        return None, confidence


# ============================================================
# SECTION 5: ATTENDANCE APPLICATION CLASS
# ============================================================

class AttendanceSystem:

    def __init__(self):

        self.database = DatabaseManager()

        self.face_system = FaceRecognition()

        self.last_recognition = {}


    # --------------------------------------------------------
    # Display application heading
    # --------------------------------------------------------

    def display_header(self):

        print("\n" + "=" * 60)

        print(
            "       AI-BASED ATTENDANCE MANAGEMENT SYSTEM"
        )

        print("=" * 60)


    # --------------------------------------------------------
    # Register student information and face
    # --------------------------------------------------------

    def register_new_student(self):

        print("\nSTUDENT REGISTRATION")

        print("-" * 40)

        name = input("Enter student name: ").strip()

        roll_number = input(
            "Enter student roll number: "
        ).strip()

        department = input(
            "Enter department: "
        ).strip()

        if not name or not roll_number:

            print("Name and roll number are required.")

            return

        student_id = self.database.register_student(
            name,
            roll_number,
            department
        )

        if student_id is None:

            return

        print("\nStudent registered successfully.")

        print("Student ID:", student_id)

        print("\nCollecting face samples...")

        successful = self.face_system.capture_faces(
            student_id
        )

        if successful:

            self.face_system.train_model()

        else:

            print(
                "Face registration was not completed."
            )


    # --------------------------------------------------------
    # Start live attendance recognition
    # --------------------------------------------------------

    def start_attendance(self):

        if not self.face_system.model_available:

            print("Please train the model first.")

            return

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():

            print("Camera not available.")

            return

        print("\nAttendance system started.")

        print("Press Q to exit.")

        try:

            while True:

                success, frame = camera.read()

                if not success:

                    break

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                detected_faces = (
                    self.face_system.detect_faces(gray)
                )

                for (x, y, w, h) in detected_faces:

                    face_image = gray[
                        y:y+h,
                        x:x+w
                    ]

                    student_id, confidence = (
                        self.face_system.recognize_face(
                            face_image
                        )
                    )

                    if student_id is not None:

                        student = self.database.get_student(
                            int(student_id)
                        )

                        if student is not None:

                            name = student[1]

                            roll = student[2]

                            # Prevent repeated recognition
                            # from recording attendance again.
                            current_time = time.time()

                            last_time = (
                                self.last_recognition.get(
                                    int(student_id), 0
                                )
                            )

                            if (
                                current_time - last_time
                                >= RECOGNITION_COOLDOWN
                            ):

                                self.database.mark_attendance(
                                    int(student_id)
                                )

                                self.last_recognition[
                                    int(student_id)
                                ] = current_time

                            label = f"{name} ({roll})"

                            color = (0, 255, 0)

                        else:

                            label = "Unknown Student"

                            color = (0, 0, 255)

                    else:

                        label = "Unknown Face"

                        color = (0, 0, 255)

                    # Draw rectangle around the detected face.
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x+w, y+h),
                        color,
                        2
                    )

                    # Display recognized student information.
                    cv2.putText(
                        frame,
                        label,
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                cv2.imshow(
                    "AI Attendance System",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

        finally:

            camera.release()

            cv2.destroyAllWindows()

        print("Attendance session ended.")


    # --------------------------------------------------------
    # Display registered students
    # --------------------------------------------------------

    def show_students(self):

        students = self.database.get_students()

        print("\nREGISTERED STUDENTS")

        print("-" * 70)

        if not students:

            print("No students registered.")

            return

        for student in students:

            student_id, name, roll, department = student

            print("\nStudent ID:", student_id)

            print("Name:", name)

            print("Roll Number:", roll)

            print("Department:", department)


    # --------------------------------------------------------
    # Display attendance records
    # --------------------------------------------------------

    def show_attendance(self):

        records = self.database.get_attendance()

        print("\nATTENDANCE RECORDS")

        print("-" * 70)

        if not records:

            print("No attendance records found.")

            return

        for record in records:

            name, roll, date, attendance_time, status = (
                record
            )

            print(
                f"{name} | {roll} | {date} | "
                f"{attendance_time} | {status}"
            )


    # --------------------------------------------------------
    # Generate CSV attendance report
    # --------------------------------------------------------

    def export_report(self):

        records = self.database.get_attendance()

        if not records:

            print("No attendance data to export.")

            return

        current_date = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = os.path.join(
            REPORT_DIR,
            f"attendance_{current_date}.csv"
        )

        with open(
            filename,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "Student Name",
                "Roll Number",
                "Date",
                "Time",
                "Status"
            ])

            writer.writerows(records)

        print("\nReport exported successfully.")

        print("File location:", filename)


    # --------------------------------------------------------
    # Display individual attendance summary
    # --------------------------------------------------------

    def student_summary(self):

        try:

            student_id = int(
                input("Enter student ID: ")
            )

        except ValueError:

            print("Invalid student ID.")

            return

        student = self.database.get_student(
            student_id
        )

        if student is None:

            print("Student not found.")

            return

        total = self.database.attendance_summary(
            student_id
        )

        print("\nSTUDENT ATTENDANCE SUMMARY")

        print("Name:", student[1])

        print("Roll Number:", student[2])

        print("Total attendance days:", total)


    # --------------------------------------------------------
    # Main application menu
    # --------------------------------------------------------

    def run(self):

        while True:

            self.display_header()

            print("1. Register New Student")

            print("2. Start Face Recognition Attendance")

            print("3. View Registered Students")

            print("4. View Attendance Records")

            print("5. Export Attendance to CSV")

            print("6. View Student Attendance Summary")

            print("7. Retrain Face Recognition Model")

            print("8. Exit")

            print("=" * 60)

            choice = input(
                "Enter your choice: "
            ).strip()

            if choice == "1":

                self.register_new_student()

            elif choice == "2":

                self.start_attendance()

            elif choice == "3":

                self.show_students()

            elif choice == "4":

                self.show_attendance()

            elif choice == "5":

                self.export_report()

            elif choice == "6":

                self.student_summary()

            elif choice == "7":

                self.face_system.train_model()

            elif choice == "8":

                print("\nThank you for using the system.")

                break

            else:

                print("\nInvalid choice.")

            input("\nPress Enter to continue...")


# ============================================================
# SECTION 6: MAIN PROGRAM EXECUTION
# ============================================================

def main():

    try:

        # Create all necessary project directories.
        create_directories()

        # Initialize the attendance application.
        application = AttendanceSystem()

        # Start the application.
        application.run()

    except KeyboardInterrupt:

        print("\nApplication interrupted by user.")

    except Exception as error:

        print("\nAn unexpected error occurred:")

        print(error)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
