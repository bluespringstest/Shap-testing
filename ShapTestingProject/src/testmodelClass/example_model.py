import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

class ExampleModel:
    def __init__(self, data, target_name):
        # Convert to a path relative to the project's data directory
        data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", data)
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Data file {data_path} does not exist"
                f"Expected location: {data_path}"
            )
        self.data = pd.read_csv(data_path)
        self.target_name = target_name

    # The rest of the class remains unchanged

    def get_data(self):
        # Return the already loaded Dataframe
        return self.data

    def get_target(self):
        data_frame = self.get_data()
        y = data_frame[self.target_name]
        return y

    def get_features(self):
        data_frame = self.get_data()
        # Exclude the target column identified in self.target_name
        feature_data = data_frame.drop(columns=[self.target_name])
        return feature_data

    def convert_categorical(self, data=None):
        """
        Convert object columns to a category for XGBoost categorical support.

        Args:
            data: Dataframe to convert. If None, uses self.get_data()

        Returns:
            XGBoost Dataframe with categorical features converted to categorical features.
        """
        if data is None:
            set_data = self.get_data()
        else:
            set_data = data
        try:
            for col in set_data.select_dtypes(include=['object']).columns:
                if col != self.get_target().name: # Ensure target_name is not included
                    set_data[col] = set_data[col].astype('category')
        except Exception as e:
            # Only handle exception if the error is due to the category not being an int value
            if any(
                str(err).lower().find('int') != -1 or str(err).lower().find('integer') != -1
                for err in ([e] if not hasattr(e, 'args') else e.args)
            ):
                modified_data = set_data.copy()
                for col in modified_data.select_dtypes(include=['category']).columns:
                    modified_data[col] = modified_data[col].cat.codes
                modified_data.to_csv(self.data.replace(".csv", "_modified.csv"), index=False)
            raise e
        return set_data

    def train_test_split(self, test_size=0.2, random_state=150):
        # Convert categorical columns before splitting
        self.convert_categorical()
        x = self.get_features()
        y = self.get_target()
        x_train, x_test, y_train, y_test = train_test_split(
            x, y,
            test_size=test_size,
            random_state=random_state
        )
        return x_train, x_test, y_train, y_test

    def create_dmatrix(self, data=None, label=None, enable_categorical=True):
        """
        Create DMatrix from data and label

        Args:
            data: Dataframe containing data. If None, uses train_split data
            label: Optional labels for the data. If None and the data is None, then it uses labels from train_test_split
            enable_categorical: If True, enable categorical features for XGBoost

        Returns:
            If data is None: Tuple of (Train DMatrix, Test DMatrix).
            If data is not None: Single Tuple object of (Train DMatrix, Test DMatrix).
        """

        if data is None:
            # Create train and test DMatrix objects from train_test_split
            x_train, x_test, y_train, y_test = self.train_test_split()
            train = xgb.DMatrix(x_train, label=y_train, enable_categorical=enable_categorical)
            test = xgb.DMatrix(x_test, label=y_test, enable_categorical=enable_categorical)
            return train, test
        else:
            # Convert categorical column in the input data
            categorical_data = self.convert_categorical(data)
            return xgb.DMatrix(categorical_data, label=label, enable_categorical=enable_categorical)


    def train_model(self, num_boost_round=15, parameters=None):
        if parameters is None:
            parameters = {
                'learning_rate': 0.3,
                'max_depth': 6,
                'colsample_bytree': 1,
                'subsample': 1,
                'min_child_weight': 1,
                'gamma': 0,
                'random_state': 150,
                'eval_metric': 'rmse',
                'objective': 'reg:squarederror',
            }
        # Create DMatrix for training and testing
        x_train, x_test, y_train, y_test = self.train_test_split()
        train = self.create_dmatrix(data=x_train, label=y_train)
        test = self.create_dmatrix(data=x_test, label=y_test)
        model = xgb.train(
            params=parameters,
            dtrain=train,
            num_boost_round=num_boost_round,
            evals=[(test, self.get_target().name)],
            verbose_eval=False
        )
        model.save_model("trained_model.json")
        return model

    def prediction(self, model, dmatrix_data=None):
        """
        Make predictions using the trained model.

        Args:
            model: Trained model
            dmatrix-data: DMatrix data. If None, uses test data from create-dmatrix

        Returns:
            list: Model predictions as Python float values
        """
        if dmatrix_data is None:
            _, test_data = self.create_dmatrix()
        else:
            test_data = dmatrix_data
        # Convert numpty array predictions to python float values
        return [float(x) for x in model.predict(test_data)]

    def evaluate_model(self, model):
        """
        Make predictions using the trained model and evaluate them.
        """
        _, Test = self.create_dmatrix()
        pred = self.prediction(model)
        y_test = Test.get_label()

        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)

        return mae, mse, rmse