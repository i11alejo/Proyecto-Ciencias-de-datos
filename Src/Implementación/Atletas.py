import sqlite3
import numpy as np
import pandas as pd

DB_NAME = "Atletas.db"


def generar_historico_entrenamiento(n_registros: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clases = ["Low", "Medium", "High"] * (n_registros // 3)
    rng.shuffle(clases)
    filas = []

    for clase in clases:
        if clase == "High":
            fatigue_index = round(float(rng.uniform(1.5, 3.6)), 2)
            fatigue_level = round(float(rng.uniform(2.0, 4.2)), 1)
            sleep_quality = round(float(rng.uniform(7.5, 9.5)), 1)
            session_duration = int(rng.integers(40, 70))
            srpe = round(float(rng.uniform(3.5, 5.8)), 1)
            training_hr = int(rng.integers(130, 152))
        elif clase == "Medium":
            fatigue_index = round(float(rng.uniform(4.0, 6.4)), 2)
            fatigue_level = round(float(rng.uniform(4.5, 6.8)), 1)
            sleep_quality = round(float(rng.uniform(5.8, 7.8)), 1)
            session_duration = int(rng.integers(60, 95))
            srpe = round(float(rng.uniform(5.2, 7.4)), 1)
            training_hr = int(rng.integers(145, 168))
        else:  # "Low"
            fatigue_index = round(float(rng.uniform(6.8, 9.5)), 2)
            fatigue_level = round(float(rng.uniform(7.0, 9.5)), 1)
            sleep_quality = round(float(rng.uniform(3.5, 6.2)), 1)
            session_duration = int(rng.integers(85, 130))
            srpe = round(float(rng.uniform(7.2, 9.8)), 1)
            training_hr = int(rng.integers(165, 192))

        resting_hr = int(rng.integers(52, 74))
        hrv = round(float(rng.uniform(38.0, 92.0)), 1)
        spo2 = round(float(rng.uniform(95.5, 99.5)), 1)
        sleep_duration = round(float(rng.uniform(5.2, 8.8)), 1)
        movement_speed = round(float(rng.uniform(2.0, 4.1)), 2)
        accuracy = round(float(rng.uniform(68.0, 97.0)), 1)
        reaction_time = round(float(rng.uniform(0.19, 0.40)), 3)
        strength_power = round(float(rng.uniform(60.0, 94.0)), 1)
        endurance = round(float(rng.uniform(60.0, 95.0)), 1)
        repetitions = int(rng.integers(45, 155))
        sets = int(rng.integers(3, 8))
        distance_covered = round(float(rng.uniform(1.8, 7.2)), 2)
        performance_score = round(float(rng.uniform(65.0, 95.0)), 1)

        filas.append(
            (
                resting_hr, training_hr, hrv, spo2, sleep_duration,
                sleep_quality, fatigue_index, movement_speed, accuracy,
                reaction_time, strength_power, endurance, fatigue_level,
                session_duration, repetitions, sets, distance_covered,
                srpe, performance_score, clase,
            )
        )

    columnas = [
        "Resting_HR", "Training_HR", "HRV", "SpO2", "Sleep_Duration",
        "Sleep_Quality", "Fatigue_Index", "Movement_Speed", "Accuracy",
        "Reaction_Time", "Strength_Power", "Endurance", "Fatigue_Level",
        "Session_Duration", "Repetitions", "Sets", "Distance_Covered",
        "SRPE", "Performance_Score", "Optimal_Load_Class",
    ]
    return pd.DataFrame(filas, columns=columnas)


def generar_20_atletas_gimnasio(n_atletas: int = 20, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    nombres = [
        "Carlos Mendoza", "Valentina Rojas", "Mateo Castellanos", "Camila Vargas",
        "Sebastián Torres", "Laura Quintero", "Andrés Morales", "Sofía Herrera",
        "Diego Castañeda", "Isabella Pardo", "Felipe Guzmán", "Mariana Ospina",
        "Alejandro León", "Daniela Ríos", "Samuel Bermúdez", "Valeria Castro",
        "Julián Pineda", "Natalia Suárez", "Nicolás Delgado", "Gabriela Nieto",
    ]
    categorias_peso = ["52 kg", "56 kg", "60 kg", "65 kg", "70 kg", "75 kg", "80 kg", "85 kg"]

    columnas = [
        "Codigo", "Atleta_Nombre", "Categoria_Peso",
        "Resting_HR", "Training_HR", "HRV", "SpO2",
        "Sleep_Duration", "Sleep_Quality", "Fatigue_Index",
        "Movement_Speed", "Accuracy", "Reaction_Time", "Strength_Power",
        "Endurance", "Fatigue_Level", "Session_Duration", "Repetitions",
        "Sets", "Distance_Covered", "SRPE", "Performance_Score",
    ]

    filas = []
    for i in range(n_atletas):
        codigo = f"ATL-{i + 1:02d}"
        nombre = nombres[i]
        categoria = str(rng.choice(categorias_peso))

        fatigue_index = round(float(rng.uniform(1.5, 9.4)), 2)
        fatigue_level = round(float(np.clip(fatigue_index + rng.normal(0, 0.7), 1.5, 9.8)), 1)
        sleep_quality = round(float(np.clip(9.8 - fatigue_index * 0.55 + rng.normal(0, 0.6), 3.0, 9.8)), 1)
        sleep_duration = round(float(np.clip(8.8 - fatigue_index * 0.32 + rng.normal(0, 0.5), 4.5, 9.2)), 1)

        resting_hr = int(np.clip(50 + fatigue_index * 2.2 + rng.normal(0, 3), 48, 82))
        training_hr = int(np.clip(126 + fatigue_index * 5.8 + rng.normal(0, 6), 120, 194))
        hrv = round(float(np.clip(88.0 - fatigue_index * 4.5 + rng.normal(0, 5), 32.0, 98.0)), 1)
        spo2 = round(float(np.clip(99.2 - fatigue_index * 0.25 + rng.normal(0, 0.3), 95.0, 99.8)), 1)

        session_duration = int(np.clip(38 + fatigue_index * 8.5 + rng.normal(0, 10), 35, 135))
        srpe = round(float(np.clip(3.2 + fatigue_index * 0.62 + rng.normal(0, 0.6), 2.5, 9.8)), 1)
        repetitions = int(np.clip(45 + session_duration * 0.8 + rng.normal(0, 12), 40, 170))
        sets = int(np.clip(round(session_duration / 20), 3, 8))
        distance_covered = round(float(np.clip(session_duration * 0.055 + rng.normal(0, 0.6), 1.5, 7.8)), 2)

        movement_speed = round(float(rng.uniform(2.0, 4.1)), 2)
        accuracy = round(float(np.clip(94.0 - fatigue_index * 1.8 + rng.normal(0, 3.0), 65.0, 98.0)), 1)
        reaction_time = round(float(np.clip(0.21 + fatigue_index * 0.014 + rng.normal(0, 0.015), 0.18, 0.42)), 3)
        strength_power = round(float(rng.uniform(60.0, 94.0)), 1)
        endurance = round(float(np.clip(90.0 - fatigue_index * 1.6 + rng.normal(0, 3.5), 55.0, 96.0)), 1)
        performance_score = round(float(np.clip(92.0 - fatigue_index * 2.0 + rng.normal(0, 3.0), 60.0, 96.0)), 1)

        filas.append(
            (
                codigo, nombre, categoria,
                resting_hr, training_hr, hrv, spo2,
                sleep_duration, sleep_quality, fatigue_index,
                movement_speed, accuracy, reaction_time, strength_power,
                endurance, fatigue_level, session_duration, repetitions,
                sets, distance_covered, srpe, performance_score,
            )
        )

    return pd.DataFrame(filas, columns=columnas)


def inicializar_bd() -> None:
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS historico_entrenamiento")
    cursor.execute("DROP TABLE IF EXISTS atletas_gimnasio")

    cursor.execute(
        """
        CREATE TABLE historico_entrenamiento (
            Registro_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Resting_HR INTEGER,
            Training_HR INTEGER,
            HRV REAL,
            SpO2 REAL,
            Sleep_Duration REAL,
            Sleep_Quality REAL,
            Fatigue_Index REAL,
            Movement_Speed REAL,
            Accuracy REAL,
            Reaction_Time REAL,
            Strength_Power REAL,
            Endurance REAL,
            Fatigue_Level REAL,
            Session_Duration INTEGER,
            Repetitions INTEGER,
            Sets INTEGER,
            Distance_Covered REAL,
            SRPE REAL,
            Performance_Score REAL,
            Optimal_Load_Class TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE atletas_gimnasio (
            Player_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Codigo TEXT NOT NULL,
            Atleta_Nombre TEXT NOT NULL,
            Categoria_Peso TEXT NOT NULL,
            Resting_HR INTEGER,
            Training_HR INTEGER,
            HRV REAL,
            SpO2 REAL,
            Sleep_Duration REAL,
            Sleep_Quality REAL,
            Fatigue_Index REAL,
            Movement_Speed REAL,
            Accuracy REAL,
            Reaction_Time REAL,
            Strength_Power REAL,
            Endurance REAL,
            Fatigue_Level REAL,
            Session_Duration INTEGER,
            Repetitions INTEGER,
            Sets INTEGER,
            Distance_Covered REAL,
            SRPE REAL,
            Performance_Score REAL
        )
        """
    )

    df_hist = generar_historico_entrenamiento()
    df_atletas = generar_20_atletas_gimnasio()

    df_hist.to_sql("historico_entrenamiento", conn, if_exists="append", index=False)
    df_atletas.to_sql("atletas_gimnasio", conn, if_exists="append", index=False)

    conn.commit()
    conn.close()
    print("Base de datos creada con exito.")


if __name__ == "__main__":
    inicializar_bd()