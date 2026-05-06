import tkinter as tk

from main import load_points
from main import plot_comparison
from main import polynomial_regression
from main import polynomial_value
from main import compute_errors


x, y = load_points("data.csv")
previous_degree = None


def run_plot():
    global previous_degree

    degree_text = degree_entry.get()

    try:
        degree = int(degree_text)
    except ValueError:
        result_label.config(text="Please enter a valid integer degree.")
        return

    if degree < 1:
        result_label.config(text="Degree must be at least 1.")
        return

    if degree >= len(x) - 1:
        result_label.config(text="Degree must be less than number of data points minus 1.")
        return

    old_degree = previous_degree
    previous_degree = degree

    coefficients = polynomial_regression(x, y, degree)
    y_pred = polynomial_value(coefficients, x)

    sse, mse, rmse, r2 = compute_errors(y, y_pred)

    result_text = "Degree: " + str(degree)
    result_text = result_text + "\nRMSE: " + str(round(rmse, 4))
    result_text = result_text + "\nR2: " + str(round(r2, 4))

    result_label.config(text=result_text)

    plot_comparison(x, y, degree, old_degree)


root = tk.Tk()
root.title("Interpolation and Approximation GUI")
root.geometry("450x300")

title_label = tk.Label(root, text="Interpolation vs Approximation", font=("Arial", 14))
title_label.pack(pady=10)

degree_label = tk.Label(root, text="Enter polynomial degree:")
degree_label.pack()

degree_entry = tk.Entry(root)
degree_entry.pack(pady=5)

plot_button = tk.Button(root, text="Plot Comparison", command=run_plot, width=18, height=2)
plot_button.pack(pady=10)

result_label = tk.Label(root, text="Result will appear here.")
result_label.pack(pady=10)



quit_button = tk.Button(root, text="Quit", command=root.destroy, width=18, height=2)
quit_button.pack(pady=5)

root.mainloop()