# Generic training module, to be used by all the models of the repo
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid


import torch 
import torch.nn.functional as F 
from torch.optim import Adam 
from torch.utils.data import TensorDataset, DataLoader

from dataset.tweeteval import N_CLASSES

SEED = 2026
device = torch.device("cuda" if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# Model input as a tensor, tensors are kept as they are.
def to_input(X):
    if not torch.is_tensor(X):
        X = torch.tensor(X, dtype=torch.float32)
    return X

# Tensor and dataloader object creation
def make_loader(X, y, batch_size, shuffle):
    dataset = TensorDataset(to_input(X),
                            torch.tensor(y, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

# Class weights for the imbalanced classes
# weight is given by w_c = n_samples/(n_classes * n_c)
# when n_c is small (i.e rare class) the weight is bigger
def class_weights(y):
    counts = np.bincount(y, minlength=N_CLASSES) # number of training tweets per class
    return torch.tensor(len(y) / (N_CLASSES * counts), dtype=torch.float32).to(device)

# Train Helper Function
def train(model, train_loader, val_loader, optimizer, criterion, max_epochs=200, patience=10, k=5, clip=None, verbose=True):
    history = {'train_loss': [], 'val_loss': []}
    ckpts = [] # we store the k best tuples of (val_loss, epoch, state_dict) -for the ensembles-
    best_val, bad_epochs = float('inf'), 0
    model.to(device)
    for epoch in range(1, max_epochs + 1):
        model.train()  # Set the model to training mode which enables dropout
        running_loss = 0.0  # Track the loss for the epoch

        # This internal loop is where the optimizer sees all of the training data
        for features, labels in train_loader:
            features = features.to(device)  # Move features to device
            labels = labels.to(device)  # Move labels to device

            optimizer.zero_grad()  # Reset gradients before backpropagation

            # Forward pass computes the models output logits
            outputs = model(features)

            # Calculate the loss (labels are class indices, not one-hot)
            loss = criterion(outputs, labels)
            loss.backward()  # Backward pass
             
            # if the norm of all the gradients exceeds clip, they are rescaled to norm clip
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

            optimizer.step()  # Update the model parameters

            # Accumulate the training losses
            running_loss += loss.item()

        # Average (over one epoch) train loss
        train_loss = running_loss / len(train_loader)

        # validation phase
        model.eval()  # Disable dropout
        val_running = 0
        with torch.no_grad():  # no gradients needed for evaluation
            # The same loop but with val dataloader
            # We don't need to reset the gradients or do a backward pass
            # because we don't change the models weights, we only evaluate
            for features, labels in val_loader:

                features = features.to(device)  # Move features to device
                labels = labels.to(device)  # Move labels to device
                
                # Forward pass computes the models output logits
                outputs = model(features)
                
                # Calculate the loss (labels are class indices, not one-hot)
                loss = criterion(outputs, labels)

                # Accumulate the validation losses
                val_running += loss.item()

        # Average (over one epoch) validation loss
        val_loss = val_running / len(val_loader)

        if verbose:
            print(f"Epoch [{epoch}/{max_epochs}], Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")
            

        # Store current epoch's train/val losses
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # Keep the best k checkpoints
        # We need deepcopy because state_dict returns references to the model's tensors
        # so at every optimizer.step the tensors would change
        # meaning at the end of training we would end up with the k last epoch ckpts 
        ckpts.append((val_loss, epoch, copy.deepcopy(model.state_dict())))
        ckpts = sorted(ckpts, key=lambda ckpt: ckpt[0])[:k] #sort using the val_loss as key and store the k best

        # Early stopping logic
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1
            # If the val loss does not improve for patience epochs stop the training
            if bad_epochs >= patience:
                break

    print(f'Stopped at epoch {epoch} | best epoch {ckpts[0][1]} (val loss {ckpts[0][0]:.4f})')
    model.load_state_dict(ckpts[0][2])     # restore the best weights
    return history, ckpts

# Helper function
# from model's output logits to probability distribution
@torch.no_grad()
def predict_proba(model, X, batch_size=1024):
    model.eval()
    X = to_input(X)

    logits = []
    for batch in torch.split(X, batch_size): # splits X into chunks of size batch_size
        logits.append(model(batch.to(device))) # logits of the current chunk (b, N_CLASSES)
    logits = torch.cat(logits, dim=0) #  concatenate them (n, N_CLASSES)

    return F.softmax(logits, dim=1).cpu().numpy() 

# Trains one model with the given hyperparameters
# build_model: function that creates the model from keyword arguments (all params except lr)
# params: hyperparameters of the model + 'lr' (learning rate of Adam)
# **train_kwargs: extra options of train (e.g. patience, verbose)
def fit(build_model, params, X_tr, y_tr, X_val, y_val, criterion, batch_size=256, **train_kwargs):
    torch.manual_seed(SEED)
    train_loader = make_loader(X_tr, y_tr, batch_size, shuffle=True)
    val_loader   = make_loader(X_val, y_val,   batch_size, shuffle=False)
    model_params = {k: v for k, v in params.items() if k != 'lr'} # all the params except lr
    model = build_model(**model_params)
    optimizer = Adam(model.parameters(), lr=params['lr'])
    history, ckpts = train(model, train_loader, val_loader, optimizer, criterion, **train_kwargs)
    return model, history, ckpts

# Grid search: trains one model per combination of the grid and scores it on the validation set
# Returns the table of all combinations (sorted by validation macro-F1)
# and the best combination as a dict, ready to be passed to fit
def run_grid(grid, build_model, X_tr, y_tr, X_val, y_val, criterion, **train_kwargs):
    results = []
    for params in ParameterGrid(grid):
        model, history, ckpts = fit(build_model, params, X_tr, y_tr, X_val, y_val, criterion, **train_kwargs)
        val_proba = predict_proba(model, X_val)
        results.append({**params, 'best_epoch': ckpts[0][1], 'val_loss': ckpts[0][0],
                        'val_macro_f1': f1_score(y_val, val_proba.argmax(1), average='macro')})
    grid_df = pd.DataFrame(results).sort_values('val_macro_f1', ascending=False)
    best = max(results, key=lambda r: r['val_macro_f1'])
    best_params = {k: best[k] for k in grid}
    return grid_df, best_params


# Training and validation loss per epoch
def plot_losses(history, best_epoch, title, ax=None):
    if ax is None:                                  
        _, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'o-', label='Training loss')
    ax.plot(epochs, history['val_loss'], 's-', label='Validation loss')
    ax.axvline(best_epoch, color='gray', linestyle='--', label=f'Best epoch ({best_epoch})')
    ax.set(title=title, xlabel='Epoch', ylabel='Weighted cross-entropy')
    ax.legend()
    ax.grid(alpha=0.3)