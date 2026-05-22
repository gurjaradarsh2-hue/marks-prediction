import pandas as pd
import numpy as np
import os
from typing import Union, Tuple

class DataGenerator:
    """
    Handles generation of synthetic student academic data, loading, cleaning, 
    and preprocessing of student datasets for machine learning.
    """
    
    REQUIRED_COLUMNS = [
        "Study_Hours",
        "Attendance",
        "Sleep_Hours",
        "Previous_Marks",
        "Assignments_Completed",
        "Final_Marks"
    ]
    
    @staticmethod
    def generate_synthetic_data(num_samples: int = 500, seed: int = 42) -> pd.DataFrame:
        """
        Generates a realistic synthetic dataset representing student lifestyle 
        and academic factors, correlated with their final exam marks.
        """
        np.random.seed(seed)
        
        # 1. Study Hours (1.0 to 12.0 hours/day)
        study_hours = np.random.uniform(1.0, 12.0, num_samples)
        
        # 2. Attendance percentage (50% to 100%) - slightly correlated with study hours
        attendance_base = np.random.uniform(50.0, 100.0, num_samples)
        attendance = 0.8 * attendance_base + 0.2 * (study_hours / 12.0 * 50.0 + 50.0)
        attendance = np.clip(attendance, 50.0, 100.0)
        
        # 3. Sleep hours per night (4.0 to 10.0 hours)
        sleep_hours = np.random.uniform(4.0, 10.0, num_samples)
        
        # 4. Previous exam marks (40 to 100) - correlated with attendance and study hours
        prev_marks_base = np.random.uniform(40.0, 100.0, num_samples)
        prev_marks = 0.6 * prev_marks_base + 0.25 * attendance + 0.15 * (study_hours / 12.0 * 60.0 + 40.0)
        prev_marks = np.clip(prev_marks, 40.0, 100.0)
        
        # 5. Assignments completed (0 to 15) - correlated with study hours and attendance
        assignments_base = np.random.randint(0, 16, num_samples)
        assignments_prob = 0.5 * (study_hours / 12.0) + 0.5 * ((attendance - 50) / 50.0)
        assignments = (assignments_base * np.clip(assignments_prob + 0.5, 0.2, 1.0)).astype(int)
        assignments = np.clip(assignments, 0, 15)
        
        # 6. Final Marks calculation (correlations with some noise)
        # Base mark is 10
        # Study Hours: +3.5 per hour
        # Attendance: +0.25 per percentage point
        # Sleep Hours: +0.8 per hour
        # Previous Marks: +0.3 per mark
        # Assignments: +1.2 per assignment
        # Noise: Normal distribution with mean=0, std=3.5
        noise = np.random.normal(0, 3.5, num_samples)
        
        final_marks = (
            10.0
            + (3.5 * study_hours)
            + (0.25 * attendance)
            + (0.8 * sleep_hours)
            + (0.3 * prev_marks)
            + (1.25 * assignments)
            + noise
        )
        
        # Cap final marks to range [0.0, 100.0]
        final_marks = np.clip(final_marks, 0.0, 100.0)
        
        # Build dataframe
        df = pd.DataFrame({
            "Study_Hours": np.round(study_hours, 1),
            "Attendance": np.round(attendance, 1),
            "Sleep_Hours": np.round(sleep_hours, 1),
            "Previous_Marks": np.round(prev_marks, 1),
            "Assignments_Completed": assignments,
            "Final_Marks": np.round(final_marks, 1)
        })
        
        return df

    @classmethod
    def load_and_clean_data(cls, file_source: Union[str, os.PathLike, object]) -> pd.DataFrame:
        """
        Loads data from a file path or file-like object, cleans it by handling missing
        values, stripping whitespaces, enforcing correct data types, and validating structure.
        """
        try:
            # Load dataset
            if isinstance(file_source, (str, os.PathLike)):
                if not os.path.exists(file_source):
                    raise FileNotFoundError(f"Dataset file not found at: {file_source}")
                df = pd.read_csv(file_source)
            else:
                # Assuming it is an uploaded file object from Streamlit
                df = pd.read_csv(file_source)
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV file is empty. Please upload a file containing student records.")
        except pd.errors.ParserError:
            raise ValueError("Failed to parse the CSV file. Please check if the file format is correct and uses standard commas.")
        except Exception as e:
            raise ValueError(f"Error loading CSV file: {str(e)}")

        # 1. Standardize columns (strip whitespace, replace spaces with underscores, capital first)
        df.columns = [col.strip().replace(" ", "_").title() for col in df.columns]
        
        # Check for column name matching (flexible match if headers are slightly different)
        mapping = {}
        for col in df.columns:
            if "study" in col.lower() and "hour" in col.lower():
                mapping[col] = "Study_Hours"
            elif "attend" in col.lower():
                mapping[col] = "Attendance"
            elif "sleep" in col.lower() and "hour" in col.lower():
                mapping[col] = "Sleep_Hours"
            elif "prev" in col.lower() or "past" in col.lower():
                mapping[col] = "Previous_Marks"
            elif "assign" in col.lower():
                mapping[col] = "Assignments_Completed"
            elif "final" in col.lower() or "mark" in col.lower() or "grade" in col.lower():
                mapping[col] = "Final_Marks"
                
        df = df.rename(columns=mapping)

        # 2. Check for missing columns (except Final_Marks if they just want predictions)
        # For training, all columns must exist. For prediction only, Final_Marks can be missing.
        required_features = [col for col in cls.REQUIRED_COLUMNS if col != "Final_Marks"]
        missing_features = [col for col in required_features if col not in df.columns]
        if missing_features:
            raise KeyError(
                f"Missing required columns in dataset: {missing_features}. "
                f"Please ensure your dataset contains: Study Hours, Attendance, Sleep Hours, Previous Marks, and Assignments Completed."
            )

        # 3. Clean numeric values: convert all columns to numeric, coercion to NaN
        cols_to_check = [col for col in cls.REQUIRED_COLUMNS if col in df.columns]
        for col in cols_to_check:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 4. Handle NaN/missing values
        # Impute missing values with column medians (safer than dropna)
        for col in cols_to_check:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                # If everything is null, set a reasonable default, else use median
                if df[col].isnull().all():
                    default_vals = {
                        "Study_Hours": 6.0,
                        "Attendance": 85.0,
                        "Sleep_Hours": 7.0,
                        "Previous_Marks": 70.0,
                        "Assignments_Completed": 8,
                        "Final_Marks": 65.0
                    }
                    df[col] = df[col].fillna(default_vals[col])
                else:
                    df[col] = df[col].fillna(df[col].median())

        # 5. Sanitize range bounds to make sense academically
        if "Study_Hours" in df.columns:
            df["Study_Hours"] = df["Study_Hours"].clip(0.0, 24.0)
        if "Attendance" in df.columns:
            df["Attendance"] = df["Attendance"].clip(0.0, 100.0)
        if "Sleep_Hours" in df.columns:
            df["Sleep_Hours"] = df["Sleep_Hours"].clip(0.0, 24.0)
        if "Previous_Marks" in df.columns:
            df["Previous_Marks"] = df["Previous_Marks"].clip(0.0, 100.0)
        if "Assignments_Completed" in df.columns:
            df["Assignments_Completed"] = df["Assignments_Completed"].clip(0, 50).astype(int)
        if "Final_Marks" in df.columns:
            df["Final_Marks"] = df["Final_Marks"].clip(0.0, 100.0)

        # Drop any row which has all values empty (just in case)
        df = df.dropna(how='all')
        
        if len(df) == 0:
            raise ValueError("The dataset contains no valid records after processing.")

        return df

    @classmethod
    def get_sample_csv_template(cls) -> str:
        """
        Returns a string formatted as CSV representing a template for user upload.
        """
        return (
            "Study Hours,Attendance,Sleep Hours,Previous Marks,Assignments Completed,Final Marks\n"
            "7.5,92.0,7.5,82.0,12,85.5\n"
            "4.2,78.5,6.0,65.0,7,62.0\n"
            "9.0,95.0,8.0,90.0,14,94.0\n"
            "2.5,60.0,5.5,50.0,3,41.0\n"
            "6.0,85.0,7.0,72.0,9,71.5\n"
        )
