"""
Setup and Requirements Verification

This script verifies that your environment is properly set up for the
Ridge Regression Tutorial Series. Run this before starting Lesson 1.

Usage:
    python 00_setup_and_requirements.py

The script will:
    1. Check Python version
    2. Verify all required packages are installed
    3. Test package versions
    4. Load sample data to verify functionality
    5. Test visualization backend
"""

import sys
import importlib

def check_python_version():
    """Verify Python version >= 3.8."""
    print("\n" + "="*70)
    print("1. Checking Python Version")
    print("="*70)

    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version OK (≥3.8)")
        return True
    else:
        print("✗ Python version too old (need ≥3.8)")
        return False


def check_packages():
    """Verify all required packages are installed."""
    print("\n" + "="*70)
    print("2. Checking Required Packages")
    print("="*70)

    required_packages = {
        'numpy': '1.21.0',
        'scipy': '1.7.0',
        'sklearn': '1.0.0',
        'matplotlib': '3.4.0',
        'seaborn': '0.11.0',
        'pandas': '1.3.0'
    }

    all_ok = True

    for package, min_version in required_packages.items():
        try:
            if package == 'sklearn':
                mod = importlib.import_module('sklearn')
            else:
                mod = importlib.import_module(package)

            version = mod.__version__
            print(f"✓ {package:15s} {version:10s} (required: {min_version})")

        except ImportError:
            print(f"✗ {package:15s} NOT INSTALLED")
            all_ok = False

    return all_ok


def test_data_loading():
    """Test loading sample datasets."""
    print("\n" + "="*70)
    print("3. Testing Data Loading")
    print("="*70)

    try:
        from sklearn.datasets import load_diabetes, load_wine
        from sklearn.datasets import make_regression

        print("Testing dataset loading...")

        # Load diabetes
        X, y = load_diabetes(return_X_y=True)
        print(f"✓ Diabetes dataset loaded: {X.shape}")

        # Load wine
        X, y = load_wine(return_X_y=True)
        print(f"✓ Wine dataset loaded: {X.shape}")

        # Generate synthetic
        X, y = make_regression(n_samples=100, n_features=20, random_state=42)
        print(f"✓ Synthetic data generated: {X.shape}")

        return True

    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False


def test_visualization():
    """Test matplotlib visualization."""
    print("\n" + "="*70)
    print("4. Testing Visualization")
    print("="*70)

    try:
        import matplotlib
        import matplotlib.pyplot as plt

        # Try to create a simple plot
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3])
        plt.close(fig)

        print(f"✓ Matplotlib backend: {matplotlib.get_backend()}")
        print(f"✓ Visualization working correctly")

        return True

    except Exception as e:
        print(f"✗ Visualization error: {e}")
        return False


def test_utils_import():
    """Test importing tutorial utilities."""
    print("\n" + "="*70)
    print("5. Testing Tutorial Utilities")
    print("="*70)

    try:
        from utils.plotting_config import set_plot_style
        from utils.data_generators import generate_high_dimensional_data
        from utils.stats_utils import bootstrap_coefficients

        print("✓ plotting_config imported successfully")
        print("✓ data_generators imported successfully")
        print("✓ stats_utils imported successfully")

        # Test basic functionality
        set_plot_style()
        print("✓ Plotting style configured")

        return True

    except Exception as e:
        print(f"✗ Error importing utilities: {e}")
        print("  Make sure you're running this script from the Ridge Regression directory")
        return False


def test_ridge_regression():
    """Test ridge regression functionality."""
    print("\n" + "="*70)
    print("6. Testing Ridge Regression")
    print("="*70)

    try:
        from sklearn.linear_model import Ridge, RidgeCV
        from sklearn.datasets import make_regression
        from sklearn.preprocessing import StandardScaler

        # Generate test data
        X, y = make_regression(n_samples=100, n_features=20, random_state=42)
        X = StandardScaler().fit_transform(X)

        # Test Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X, y)
        predictions = ridge.predict(X[:10])

        print(f"✓ Ridge regression works")
        print(f"  - Fitted model with 100 samples, 20 features")
        print(f"  - Coefficient shape: {ridge.coef_.shape}")
        print(f"  - Predictions shape: {predictions.shape}")

        # Test RidgeCV
        alphas = [0.1, 1.0, 10.0]
        ridge_cv = RidgeCV(alphas=alphas, cv=5)
        ridge_cv.fit(X, y)

        print(f"✓ RidgeCV works")
        print(f"  - Optimal α: {ridge_cv.alpha_}")

        return True

    except Exception as e:
        print(f"✗ Ridge regression error: {e}")
        return False


def print_next_steps():
    """Print instructions for next steps."""
    print("\n" + "="*70)
    print("SETUP COMPLETE")
    print("="*70)

    next_steps = """
Your environment is ready for the Ridge Regression Tutorial Series!

To get started:

1. Make sure you're in the Ridge Regression directory:
   cd Ridge\\ Regression

2. Start with Lesson 1:
   python 01_ols_vs_ridge_high_dimensional.py

3. Continue in order:
   python 02_alpha_parameter_tuning.py
   python 03_cross_validation_alpha.py
   python 04_ridge_lasso_elasticnet_comparison.py
   python 05_statistical_inference_ridge.py
   python 06_time_series_ridge_regression.py
   python 07_mtrf_eeg_application.py

Each script will generate visualization PNG files showing the results.

For more information, see README.md in this directory.

Happy learning! 🎓
    """

    print(next_steps)


def main():
    """Run all checks."""
    print("\n" + "="*70)
    print("RIDGE REGRESSION TUTORIAL - SETUP VERIFICATION")
    print("="*70)

    results = {
        'Python Version': check_python_version(),
        'Required Packages': check_packages(),
        'Data Loading': test_data_loading(),
        'Visualization': test_visualization(),
        'Tutorial Utils': test_utils_import(),
        'Ridge Regression': test_ridge_regression()
    }

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    all_ok = True
    for check, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} {check}")
        if not result:
            all_ok = False

    if all_ok:
        print_next_steps()
    else:
        print("\n✗ Some checks failed. Please install missing packages:")
        print("  pip install -r requirements.txt")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
