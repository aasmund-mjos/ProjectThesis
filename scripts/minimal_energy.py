import numpy as np
from scipy.optimize import minimize as min_func
import matplotlib.pyplot as plt

def create_classical_energy_function(J_1, J_2, D) -> callable:
    """
    Creates a function that returns the classical energy as function of rotation angle theta between neighbouring spins
    """
    return lambda x: J_1*np.cos(x)+J_2*np.cos(2*x)-D*np.sin(x)

def determine_J_1_from_n_spin_unit_cell(J_2, D, n):
    return -(2*J_2*np.sin(4*np.pi/n)+D*np.cos(2*np.pi/n))/np.sin(2*np.pi/n)

def inspect_system(J_2 = 1, D = 1, n = 5):
    J_1 = determine_J_1_from_n_spin_unit_cell(J_2, D, n)
    classical_energy_function = create_classical_energy_function(J_1, J_2, D)

    numerical_minima = min_func(classical_energy_function, 2*np.pi/n).x[0]
    energy_at_numerical_minima = classical_energy_function(numerical_minima)

    analytic_guess_minima = 2*np.pi/n
    energy_at_analytic_guess_minima = classical_energy_function(analytic_guess_minima)

    print("J_1", J_1)
    print("Numerical minima: ", numerical_minima)
    print("Analytic guess minima: ", analytic_guess_minima)

    theta_values = np.linspace(0,2*np.pi,1000)
    energy_values = classical_energy_function(theta_values)
    plt.plot(theta_values, energy_values)
    plt.hlines([energy_at_analytic_guess_minima, energy_at_numerical_minima], [0]*2, [2*np.pi]*2, colors = ["red", "blue"])
    plt.show()

def plot_J_1_as_function_of_D(n, J_2 = 1, D_n = 1000, D_min = 0, D_max = 1):
    D_values = np.linspace(D_min, D_max, D_n)
    J_1_values = determine_J_1_from_n_spin_unit_cell(J_2, D_values, n)
    plt.plot(D_values, J_1_values)
    plt.show()

inspect_system(n = 4, D = 1)