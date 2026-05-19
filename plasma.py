# Plasma Material Predictor
# ---------------------------------------------
# A compact machine learning application that predicts
# plasma-material interaction performance.
#
# Features:
# - Synthetic plasma-material dataset generation
# - Data preprocessing
# - Neural network training with PyTorch
# - Evaluation metrics
# - Interactive CLI prediction
# - Model saving/loading
# - Visualization
#
# Approximate size: ~400 lines
# ---------------------------------------------

import math
import json
import random
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import List, Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader


# =====================================================
# CONFIGURATION
# =====================================================

SEED = 42
DATASET_SIZE = 5000
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
MODEL_FILE = "plasma_predictor.pt"
SCALER_FILE = "scaler.json"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# =====================================================
# MATERIAL DEFINITIONS
# =====================================================

MATERIALS = {
    "tungsten": {
        "density": 19.3,
        "melting_point": 3422,
        "conductivity": 174,
        "atomic_number": 74,
    },
    "graphite": {
        "density": 2.2,
        "melting_point": 3652,
        "conductivity": 120,
        "atomic_number": 6,
    },
    "beryllium": {
        "density": 1.85,
        "melting_point": 1287,
        "conductivity": 200,
        "atomic_number": 4,
    },
    "molybdenum": {
        "density": 10.2,
        "melting_point": 2623,
        "conductivity": 138,
        "atomic_number": 42,
    },
}


# =====================================================
# DATA STRUCTURE
# =====================================================

@dataclass
class PlasmaSample:
    electron_temp: float
    ion_temp: float
    density: float
    magnetic_field: float
    incident_energy: float
    material_density: float
    melting_point: float
    conductivity: float
    atomic_number: float
    erosion_rate: float


# =====================================================
# SYNTHETIC DATA GENERATION
# =====================================================

class PlasmaDataGenerator:

    def __init__(self, size: int):
        self.size = size

    def generate_sample(self) -> PlasmaSample:

        material_name = random.choice(list(MATERIALS.keys()))
        material = MATERIALS[material_name]

        electron_temp = random.uniform(1, 200)
        ion_temp = random.uniform(1, 150)
        density = random.uniform(1e18, 1e21)
        magnetic_field = random.uniform(0.1, 10)
        incident_energy = random.uniform(10, 5000)

        density_scaled = density / 1e20

        erosion_rate = (
            incident_energy * 0.0008
            + electron_temp * 0.02
            + ion_temp * 0.01
            + density_scaled * 0.8
            - material["melting_point"] * 0.00008
            - material["conductivity"] * 0.001
            + material["atomic_number"] * 0.003
            + random.uniform(-0.5, 0.5)
        )

        erosion_rate = max(0.01, erosion_rate)

        return PlasmaSample(
            electron_temp,
            ion_temp,
            density_scaled,
            magnetic_field,
            incident_energy,
            material["density"],
            material["melting_point"],
            material["conductivity"],
            material["atomic_number"],
            erosion_rate,
        )

    def build_dataframe(self) -> pd.DataFrame:

        rows = []

        for _ in range(self.size):
            sample = self.generate_sample()
            rows.append(sample.__dict__)

        return pd.DataFrame(rows)


# =====================================================
# DATASET CLASS
# =====================================================

class PlasmaDataset(Dataset):

    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


# =====================================================
# MODEL
# =====================================================

class PlasmaNet(nn.Module):

    def __init__(self, input_size: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


# =====================================================
# TRAINER
# =====================================================

class Trainer:

    def __init__(self, model, train_loader, test_loader):

        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader

        self.criterion = nn.MSELoss()

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        self.train_losses = []
        self.test_losses = []

    def train_epoch(self):

        self.model.train()
        total_loss = 0

        for features, targets in self.train_loader:

            predictions = self.model(features)
            loss = self.criterion(predictions, targets)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def evaluate(self):

        self.model.eval()
        total_loss = 0

        predictions_all = []
        targets_all = []

        with torch.no_grad():

            for features, targets in self.test_loader:

                predictions = self.model(features)

                loss = self.criterion(predictions, targets)
                total_loss += loss.item()

                predictions_all.extend(predictions.numpy().flatten())
                targets_all.extend(targets.numpy().flatten())

        avg_loss = total_loss / len(self.test_loader)

        mae = mean_absolute_error(targets_all, predictions_all)
        rmse = math.sqrt(mean_squared_error(targets_all, predictions_all))
        r2 = r2_score(targets_all, predictions_all)

        return avg_loss, mae, rmse, r2

    def train(self, epochs: int):

        print("\nTraining model...\n")

        for epoch in range(epochs):

            train_loss = self.train_epoch()

            test_loss, mae, rmse, r2 = self.evaluate()

            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)

            print(
                f"Epoch {epoch+1:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Test Loss: {test_loss:.4f} | "
                f"MAE: {mae:.4f} | "
                f"RMSE: {rmse:.4f} | "
                f"R2: {r2:.4f}"
            )


# =====================================================
# UTILITY FUNCTIONS
# =====================================================

FEATURE_COLUMNS = [
    "electron_temp",
    "ion_temp",
    "density",
    "magnetic_field",
    "incident_energy",
    "material_density",
    "melting_point",
    "conductivity",
    "atomic_number",
]

TARGET_COLUMN = "erosion_rate"


class ScalerManager:

    def __init__(self, scaler: StandardScaler):
        self.scaler = scaler

    def save(self, path: str):

        data = {
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
        }

        with open(path, "w") as f:
            json.dump(data, f)

    @staticmethod
    def load(path: str):

        with open(path, "r") as f:
            data = json.load(f)

        scaler = StandardScaler()

        scaler.mean_ = np.array(data["mean"])
        scaler.scale_ = np.array(data["scale"])
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

        return scaler


# =====================================================
# VISUALIZATION
# =====================================================

class Visualizer:

    @staticmethod
    def plot_losses(train_losses, test_losses):

        plt.figure(figsize=(10, 5))

        plt.plot(train_losses, label="Train Loss")
        plt.plot(test_losses, label="Test Loss")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Testing Loss")

        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()


# =====================================================
# DATA PREPARATION
# =====================================================

class DataPipeline:

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def process(self):

        x = self.df[FEATURE_COLUMNS].values
        y = self.df[TARGET_COLUMN].values.reshape(-1, 1)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=SEED,
        )

        scaler = StandardScaler()

        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

        train_dataset = PlasmaDataset(x_train, y_train)
        test_dataset = PlasmaDataset(x_test, y_test)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        return train_loader, test_loader, scaler


# =====================================================
# PREDICTION ENGINE
# =====================================================

class Predictor:

    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(
        self,
        electron_temp,
        ion_temp,
        density,
        magnetic_field,
        incident_energy,
        material_name,
    ):

        material = MATERIALS[material_name]

        features = np.array([
            [
                electron_temp,
                ion_temp,
                density,
                magnetic_field,
                incident_energy,
                material["density"],
                material["melting_point"],
                material["conductivity"],
                material["atomic_number"],
            ]
        ])

        scaled = self.scaler.transform(features)

        tensor = torch.tensor(scaled, dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():
            prediction = self.model(tensor)

        return float(prediction.item())


# =====================================================
# MODEL SAVE/LOAD
# =====================================================

class ModelManager:

    @staticmethod
    def save_model(model, path):
        torch.save(model.state_dict(), path)

    @staticmethod
    def load_model(path, input_size):

        model = PlasmaNet(input_size)
        model.load_state_dict(torch.load(path))

        model.eval()

        return model


# =====================================================
# COMMAND LINE INTERFACE
# =====================================================

class CLI:

    def __init__(self, predictor: Predictor):
        self.predictor = predictor

    def run(self):

        print("\nInteractive Plasma Material Predictor")
        print("---------------------------------------")

        while True:

            print("\nMaterials:")

            for m in MATERIALS:
                print(f"- {m}")

            material = input("\nChoose material: ").strip().lower()

            if material not in MATERIALS:
                print("Invalid material")
                continue

            try:

                electron_temp = float(input("Electron temperature (eV): "))
                ion_temp = float(input("Ion temperature (eV): "))
                density = float(input("Density (scaled): "))
                magnetic_field = float(input("Magnetic field (T): "))
                incident_energy = float(input("Incident energy (eV): "))

                prediction = self.predictor.predict(
                    electron_temp,
                    ion_temp,
                    density,
                    magnetic_field,
                    incident_energy,
                    material,
                )

                print(
                    f"\nPredicted erosion rate: {prediction:.4f}"
                )

            except Exception as e:
                print(f"Input error: {e}")

            again = input("\nAnother prediction? (y/n): ").strip().lower()

            if again != "y":
                break


# =====================================================
# MAIN PROGRAM
# =====================================================


def main():

    print("\nGenerating synthetic plasma dataset...")

    generator = PlasmaDataGenerator(DATASET_SIZE)
    df = generator.build_dataframe()

    print(df.head())

    print("\nPreparing data...")

    pipeline = DataPipeline(df)

    train_loader, test_loader, scaler = pipeline.process()

    print("\nBuilding neural network...")

    model = PlasmaNet(len(FEATURE_COLUMNS))

    trainer = Trainer(model, train_loader, test_loader)

    trainer.train(EPOCHS)

    print("\nSaving model...")

    ModelManager.save_model(model, MODEL_FILE)

    scaler_manager = ScalerManager(scaler)
    scaler_manager.save(SCALER_FILE)

    print(f"Model saved to: {MODEL_FILE}")
    print(f"Scaler saved to: {SCALER_FILE}")

    print("\nGenerating training plot...")

    Visualizer.plot_losses(
        trainer.train_losses,
        trainer.test_losses,
    )

    print("\nLoading model for inference...")

    loaded_model = ModelManager.load_model(
        MODEL_FILE,
        len(FEATURE_COLUMNS),
    )

    loaded_scaler = ScalerManager.load(SCALER_FILE)

    predictor = Predictor(
        loaded_model,
        loaded_scaler,
    )

    sample_prediction = predictor.predict(
        electron_temp=100,
        ion_temp=80,
        density=5,
        magnetic_field=4,
        incident_energy=2000,
        material_name="tungsten",
    )

    print(
        f"\nExample prediction for tungsten: "
        f"{sample_prediction:.4f}"
    )

    launch_cli = input(
        "\nLaunch interactive prediction CLI? (y/n): "
    ).strip().lower()

    if launch_cli == "y":
        cli = CLI(predictor)
        cli.run()

    print("\nProgram completed successfully.")


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
