import csv
import numpy as np
import matplotlib.pyplot as plt


def load_points(filename):
    x_values = []
    y_values = []

    with open(filename, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            x_values.append(float(row["x"]))
            y_values.append(float(row["y"]))

    return np.array(x_values), np.array(y_values)


def read_choice(prompt, choices):
    while True:
        choice = input(prompt).strip().lower()

        if choice in choices:
            return choice

        print("Invalid choice.")


def read_int(prompt):
    while True:
        value = input(prompt).strip()

        try:
            return int(value)
        except ValueError:
            print("Please enter a valid integer.")


def lagrange_interpolation(x_data, y_data, x_value):
    total = 0.0
    n = len(x_data)

    for i in range(n):
        term = y_data[i]

        for j in range(n):
            if i != j:
                term = term * (x_value - x_data[j]) / (x_data[i] - x_data[j])

        total = total + term

    return total


def evaluate_lagrange(x_data, y_data, x_plot):
    y_plot = []

    for x_value in x_plot:
        y_value = lagrange_interpolation(x_data, y_data, x_value)
        y_plot.append(y_value)

    return np.array(y_plot)


def linear_spline_value(x_data, y_data, x_value):
    n = len(x_data)

    if x_value <= x_data[0]:
        i = 0
    elif x_value >= x_data[n - 1]:
        i = n - 2
    else:
        i = 0
        for k in range(n - 1):
            if x_data[k] <= x_value <= x_data[k + 1]:
                i = k
                break

    x0 = x_data[i]
    x1 = x_data[i + 1]
    y0 = y_data[i]
    y1 = y_data[i + 1]

    y_value = y0 + ((y1 - y0) / (x1 - x0)) * (x_value - x0)

    return y_value


def evaluate_linear_spline(x_data, y_data, x_plot):
    y_plot = []

    for x_value in x_plot:
        y_value = linear_spline_value(x_data, y_data, x_value)
        y_plot.append(y_value)

    return np.array(y_plot)


def polynomial_regression(x, y, degree):
    n = len(x)
    X = np.zeros((n, degree + 1))

    for row in range(n):
        for col in range(degree + 1):
            X[row][col] = x[row] ** col

    left = X.T @ X
    right = X.T @ y

    coefficients = np.linalg.solve(left, right)

    return coefficients


def polynomial_value(coefficients, x_values):
    y_values = np.zeros(len(x_values))

    for power in range(len(coefficients)):
        y_values = y_values + coefficients[power] * (x_values ** power)

    return y_values


def compute_errors(y_true, y_pred):
    errors = y_true - y_pred

    sse = np.sum(errors ** 2)
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    y_mean = np.mean(y_true)
    sst = np.sum((y_true - y_mean) ** 2)

    if sst == 0:
        r2 = 0
    else:
        r2 = 1 - sse / sst

    return sse, mse, rmse, r2


def plot_comparison(x, y, current_degree, previous_degree):
    x_plot = np.linspace(min(x), max(x), 200)

    y_interp = evaluate_lagrange(x, y, x_plot)
    y_spline = evaluate_linear_spline(x, y, x_plot)

    current_coefficients = polynomial_regression(x, y, current_degree)
    current_y_plot = polynomial_value(current_coefficients, x_plot)
    current_y_data = polynomial_value(current_coefficients, x)

    current_sse, current_mse, current_rmse, current_r2 = compute_errors(y, current_y_data)
    plt.close("all")
    plt.figure()
    plt.scatter(x, y, label="Data")
    plt.plot(x_plot, y_interp, label="Lagrange Interpolation")
    plt.plot(x_plot, y_spline, label="Linear Spline")
    plt.plot(x_plot, current_y_plot, label="Current Degree " + str(current_degree))

    text = "Current degree " + str(current_degree)
    text = text + "\nRMSE = " + str(round(current_rmse, 4))
    text = text + "\nR2 = " + str(round(current_r2, 4))

    if previous_degree is not None:
        previous_coefficients = polynomial_regression(x, y, previous_degree)
        previous_y_plot = polynomial_value(previous_coefficients, x_plot)
        previous_y_data = polynomial_value(previous_coefficients, x)

        previous_sse, previous_mse, previous_rmse, previous_r2 = compute_errors(y, previous_y_data)

        plt.plot(x_plot, previous_y_plot, "--", label="Previous Degree " + str(previous_degree))

        text = text + "\n\nPrevious degree " + str(previous_degree)
        text = text + "\nRMSE = " + str(round(previous_rmse, 4))
        text = text + "\nR2 = " + str(round(previous_r2, 4))

    plt.text(
        0.62,
        0.05,
        text,
        transform=plt.gca().transAxes,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Interpolation and Approximation Comparison")
    plt.legend(loc="upper left")
    plt.grid(True)
    plt.show()

    y_interp_data = evaluate_lagrange(x, y, x)
    interp_sse, interp_mse, interp_rmse, interp_r2 = compute_errors(y, y_interp_data)

    print("\nInterpolation error")
    print("SSE =", interp_sse)
    print("MSE =", interp_mse)
    print("RMSE =", interp_rmse)
    print("R2 =", interp_r2)

    print("\nCurrent polynomial approximation error")
    print("Degree =", current_degree)
    print("SSE =", current_sse)
    print("MSE =", current_mse)
    print("RMSE =", current_rmse)
    print("R2 =", current_r2)


def main():
    x, y = load_points("data.csv")

    previous_degree = None

    while True:
        print("\nMenu")
        print("1 = plot comparison")
        print("q = quit")

        choice = read_choice("Enter choice: ", {"1", "q"})

        if choice == "1":
            degree = read_int("Enter polynomial degree: ")

            if degree < 1:
                print("Degree must be at least 1.")
            elif degree >= len(x) - 1:
                print("Degree must be less than number of data points minus 1.")
            else:
                plot_comparison(x, y, degree, previous_degree)
                previous_degree = degree

        else:
            break


if __name__ == "__main__":
    main()