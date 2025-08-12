import tensorflow as tf
import numpy as np
from scipy.stats import norm  # For Black-Scholes analytical solution
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense  #type: ignore
from tensorflow.keras import Input, Model  #type: ignore  
from tensorflow.keras.optimizers import Adam #type: ignore
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import

#NOTE: Market Conditions
K = 100  #Option Strike Price  (Price to excercise at expiration)
T = 0.25 #Time .25 is one quarter
S_min = 0 #Minimum price of underlying asset over time T
S_max = 5*K  #Maximum price of underlying asset over time T (set to 5*K)
t_min = 0   #also t_0, which is 0
t_max = 0.25  #length of time (0.25, quarter)
sigma = .2    #Volotility over T, this is an estimate and assumed to be constant
r = .045       #Risk free rate, or the cost to borrow money over time T

params = {
    #NOTE: Neural Network Architecture
    'hidden_layers': [250,125,75],
    'activation': 'mish',

    #NOTE: Training
    'lr': 5e-3,
    'n_interior': 25000,
    'n_boundary': 5000,
    'n_terminal': 7000,
    'epochs': 5000,
}

def build_model():
    inputs = Input(shape=(2,))
    x = inputs

    for units in params['hidden_layers']:
        x = Dense(units, activation = params['activation'])(x)
    
    outputs = Dense(1)(x)
    return Model(inputs = inputs, outputs = outputs)

def compute_gradients(model, X):
    #dV_dS: delV/delS (first derivative w.r.t. stock price)
    #d2V_dS2: del^2V/delS^2 (second derivative w.r.t. stock price) 
    #dV_dt: delV/delt (first derivative w.r.t. time)
    #NOTE: X = (N,2) Column 0: S, Column 1 = t
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(X)
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch(X)
            V = model(X)
        dV_dX = tape1.gradient(V, X)
        dV_dS = dV_dX[:, 0:1]
        dV_dt = dV_dX[:, 1:2]
    
    d2V_dS2 = tape2.gradient(dV_dS, X)[:, 0:1]

    del tape1, tape2
    return {
         'dV_dS': dV_dS,
         'd2V_dS2': d2V_dS2,
         'dV_dt': dV_dt
     }

def collocation_points(params):
    #Generate random interior points (S,T) by getting random of each and combining them
    S_int = np.random.uniform(S_min, S_max, params['n_interior'])     
    t_int = np.random.uniform(t_min, t_max, params['n_interior'])
    X_interior =np.stack([S_int, t_int], axis=1)

    #Boundary points S = 0
    S_bound_0 = np.zeros(params['n_boundary'])
    t_bound_0 = np.random.uniform(t_min, t_max, params['n_boundary'])
    X_boundary_0 = np.stack([S_bound_0, t_bound_0], axis=1)

    #Boundary points at S = S_max
    S_bound_max = np.full(params['n_boundary'], S_max)
    t_bound_max = np.random.uniform(t_min, t_max, params['n_boundary'])
    X_boundary_max = np.stack([S_bound_max, t_bound_max,], axis=1)

    #Temrinal points t = T
    S_terminal = np.random.uniform(S_min, S_max, params['n_terminal'])
    t_terminal = np.full(params['n_terminal'], T)
    X_terminal = np.stack([S_terminal, t_terminal], axis=1)


    return X_interior.astype(np.float32), X_boundary_0.astype(np.float32), X_boundary_max.astype(np.float32), X_terminal.astype(np.float32)


def compute_loss(model, X_interior, X_boundary_0, X_boundary_max, X_terminal):
    grads = compute_gradients(model, X_interior)

    #PDE Residual
    V = model(X_interior)
    S = X_interior[:, 0:1]
    pde_residual = (grads['dV_dt'] + (0.5)*(sigma**2)*(S**2)*(grads['d2V_dS2'])
    + (r*S)*(grads['dV_dS']) - r*V)
    pde_loss = tf.reduce_mean(tf.square(pde_residual))

    #S = 0 residual
    V_bound_0 = model(X_boundary_0)
    bc_0 = tf.reduce_mean(tf.square(V_bound_0 - 0))

    #S = max residual
    V_bound_max = model(X_boundary_max)
    S_bmax = X_boundary_max[:, 0:1]
    t_bmax = X_boundary_max[:, 1:2]
    bc_max_val = S_bmax - K * tf.exp(-r * (T - t_bmax))
    bc_max = tf.reduce_mean(tf.square(V_bound_max - bc_max_val))


    #Terminal residual
    V_terminal = model(X_terminal)
    S_term = X_terminal[:, 0:1]
    payoff = tf.maximum(S_term - K, 0)
    loss_terminal = tf.reduce_mean(tf.square(V_terminal - payoff))

    return .5*pde_loss + .1*bc_0 + .1*bc_max + 0.3*loss_terminal

def train(model, params):
    optimizer = Adam(learning_rate=params['lr'])
    epochs = params['epochs']





    @tf.function
    def train_step(X_interior, X_boundary_0, X_boundary_max, X_terminal):
        with tf.GradientTape() as tape:
            loss = compute_loss(
                model,
                tf.convert_to_tensor(X_interior, dtype=tf.float32),
                tf.convert_to_tensor(X_boundary_0, dtype=tf.float32),
                tf.convert_to_tensor(X_boundary_max, dtype=tf.float32),
                tf.convert_to_tensor(X_terminal, dtype=tf.float32)
            )
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    for epoch in range(epochs):
        X_interior, X_boundary_0, X_boundary_max, X_terminal = collocation_points(params)
        loss = train_step(X_interior, X_boundary_0, X_boundary_max, X_terminal)
        loss_val = loss.numpy()



        if epoch > 0 and epoch % 500 == 0:
            old_lr = optimizer.learning_rate.numpy()
            new_lr = max(old_lr * 0.65, 1e-6)
            optimizer.learning_rate.assign(new_lr)
            print(f"Learning rate reduced to {new_lr:.6e}")


        if (epoch % 100 == 0) or (epoch == epochs - 1): 
            print(f"Epoch {epoch+1}/{params['epochs']} - Loss: {loss.numpy():.6f}")


def black_scholes_call_price(S, K, T, t, sigma, r):
    tau = T - t
    price = np.zeros_like(S)

    # Avoid division by zero or log(0)
    valid = (tau > 1e-12) & (S > 1e-12)

    d1 = np.zeros_like(S)
    d2 = np.zeros_like(S)

    d1[valid] = (np.log(S[valid] / K) + (r + 0.5 * sigma**2) * tau[valid]) / (sigma * np.sqrt(tau[valid]))
    d2[valid] = d1[valid] - sigma * np.sqrt(tau[valid])

    price[valid] = S[valid] * norm.cdf(d1[valid]) - K * np.exp(-r * tau[valid]) * norm.cdf(d2[valid])
    price[~valid] = np.maximum(S[~valid] - K, 0)  # At maturity or invalid inputs

    return price


def evaluate_model(model, S_vals, t_vals):
    S_grid, t_grid = np.meshgrid(S_vals, t_vals)
    X_test = np.stack([S_grid.ravel(), t_grid.ravel()], axis=1)

    # PINN predictions
    V_pred = model(tf.convert_to_tensor(X_test, dtype=tf.float32)).numpy().reshape(S_grid.shape)

    # Closed form solution
    V_true = black_scholes_call_price(S_grid, K, T, t_grid, sigma, r)

    # Mean Absolute Error
    mae = np.mean(np.abs(V_pred - V_true))
    print(f"Mean Absolute Error between PINN and Black-Scholes: {mae:.6f}")

    # Plot surfaces side-by-side
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot_surface(S_grid, t_grid, V_true, cmap='viridis')
    ax1.set_title('Black-Scholes Analytical Solution')
    ax1.set_xlabel('Stock Price S')
    ax1.set_ylabel('Time t')
    ax1.set_zlabel('Option Price V')

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(S_grid, t_grid, V_pred, cmap='viridis')
    ax2.set_title('PINN Predicted Solution')
    ax2.set_xlabel('Stock Price S')
    ax2.set_ylabel('Time t')
    ax2.set_zlabel('Option Price V')

    plt.tight_layout()
    plt.show()



def main():
    model = build_model()
    train(model, params)

    S_vals = np.linspace(S_min, S_max, 100)
    t_vals = np.linspace(t_min, t_max, 20)  # Increased number of time slices for better visualization
    evaluate_model(model, S_vals, t_vals)

if __name__ == '__main__':
    main()
