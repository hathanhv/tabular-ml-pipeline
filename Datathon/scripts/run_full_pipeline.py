from src.data.pipeline import run_data_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.trainer import train_model

def main():
    print("Running full pipeline...")
    run_data_pipeline()
    run_feature_pipeline()
    train_model()
    print("Done!")

if __name__ == "__main__":
    main()
