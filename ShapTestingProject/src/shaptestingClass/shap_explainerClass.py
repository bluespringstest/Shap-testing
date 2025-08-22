from itertools import count

import numpy as np
import shap
import matplotlib.pyplot as plt
import pandas as pd


class Shapexplainer:
    """
    A class to compute and visualise SHAP values for a given model and dataset
    """
    def __init__(self, model, X_test):
        """
        Initialise the Shap_Explainer class

        Args:
            model: Trained machine learning model
            X_test: Test data
        """
        self.model = model
        self.X_test = X_test

    def convert_categorical_to_codes(self):
        """
        Converts categorical variables to numerical variables for Shap analysis
        Returns:
            DataFrame with categorical columns converted to codes
        :return:
        """
        x_test_shap = self.X_test.copy()
        for col in x_test_shap.select_dtypes(include=['category']).columns:
            x_test_shap[col] = x_test_shap[col].cat.codes
        return x_test_shap

    def explain_model(self):
        """
        Create a SHAP explainer and compute SHAP values - note we use the KernalExplainer method but most models use the Explainer method
        Returns:
            Tuple of (explainer, shap_values)
        """

        #fits the explainer to the model
        explainer = shap.explainers.KernelExplainer(self.model)

        #Computes the SHAP values for the test set
        shap_values = explainer.shap_values(self.convert_categorical_to_codes())

        #returns the explainer and shap_values (explainer is used for plotting), shap_values is the actual values of the testing data
        return explainer, shap_values


    def normalize_shap_contributions(self, shap_values, feature_names):
        shap_values = np.array(shap_values)
        total_abs = np.sum(np.abs(shap_values))
        if total_abs == 0:
            percentages = np.zeros_like(shap_values)
        else:
            percentages = (np.abs(shap_values) / total_abs) * 100
        df = pd.DataFrame({
            'Feature': feature_names,
            'SHAP Value': shap_values,
            'Contribution (%)': percentages
        })
        return df.sort_values(by='Contribution (%)', ascending=False).reset_index(drop=True)


    def feature_importances(self, count=0):
        """
        Calculate and return the feature importance using the explainer method for a specific instance.

        Args:
            count: Number of features to return to use for feature importance calculation

        Returns:
            List of strings containing the feature importance scores for each feature
        """
        explainer, shap_values = self.explain_model()
        features = list(self.X_test.columns)

        #Extract SHAP values for the specific instance
        if isinstance(shap_values, list):
            values = shap_values[0][count]
        else:
            values = shap_values[count]

        #Calculate normalized importance using normalize method
        normalized_df = self.normalize_shap_contributions(values, features)

        feature_importance_values = [
            f"{row['Feature']}: {'+' if row['SHAP Value'] > 0 else ''}{row['SHAP Value']:.4f} "
            f"({'+' if row['SHAP Value'] > 0 else '-'}{abs(row['Contribution (%)']):.2f}% contribution)"
            for _, row in normalized_df.iterrows()
            ]

        #Return the feature and its contribution in percentage
        return feature_importance_values

    def interpret_model_force_plot(self, feature=None, count=0, save_path=None):
        """
        Generate and save a SHAP force plot showing the contribution of a selected feature
        against all other features for a specific instance.
        """
        explainer, shap_values = self.explain_model()
        features = list(self.X_test.columns)

        # Convert to numpty array if it's not already
        x_test_values = self.convert_categorical_to_codes().iloc[count].values

        # Handle different output formats from explainer method
        if isinstance(shap_values, list):
            values = shap_values[0][count]
        else:
            values = shap_values[count]

        # Create the force plot
        shap.force_plot(
            explainer.expected_value[0] if isinstance(
                explainer.expected_value[0], np.ndarray
            ) else
            explainer.expected_value,
            values,
            x_test_values,
            matplotlib=True,
            feature_names=features
        )

        if feature is not None and feature in features:
            plt.title(f"Force Plot Highlighting Contributions of '{feature}'")

        filename = save_path if save_path else f"{count}.png"

        plt.savefig(filename, bbox_inches='tight')
        plt.close()


    def interpret_model_dependency_plot(self):
        """
        Generate and save a SHAP dependence plot for each feature.
        """
        explainer, shap_values = self.explain_model()
        # Use the first feature for the dependency plot
        feature = str(self.X_test.columns[0])


        shap.dependence_plot(
            feature,
            shap_values,
            self.X_test,
            show=True,
        )

        plt.savefig("shap_dependency_plot_graph", bbox_inches='tight')
        plt.close()

    def interpret_model_summary_plot(self):
        """
        Generate and save a SHAP summary plot.
        """
        explainer, shap_values = self.explain_model()
        shap.summary_plot(
            shap_values,
            self.X_test,
            show=True,
        )
        plt.savefig("shap_summary_graph", bbox_inches='tight')
        plt.close()




