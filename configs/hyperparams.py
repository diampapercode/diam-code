"""Hyperparameters from Optuna-tuned configurations."""

ZIGZAG_HP = {
    'lr': 0.0014476,
    'weight_decay': 0.000679,
    'hidden_dim': 64,
    'use_alignment': True,
    'use_discretized_gaps': False,
    'batch_size': 32,
    'audio_dim': 1024,
    'text_dim': 768,
}

NSP_HP = {
    **ZIGZAG_HP,
    'nsp_weight': 0.2,
}

DIALOGUE_RNN_HP = {
    'lr': 0.0014476,
    'weight_decay': 0.000679,
    'hidden_dim': 64,
    'use_alignment': True,
    'use_discretized_gaps': False,
    'batch_size': 32,
    'audio_dim': 1024,
    'text_dim': 768,
    'listener_update': False,
}

TRAINING = {
    'max_epochs': 100,
    'patience_zigzag': 20,
    'patience_dialogue_rnn': 20,
    'n_reps': 10,
    'n_folds': 5,
    'val_split': 0.1,
    'seed': 0,
    'scheduler_factor': 0.5,
    'scheduler_patience': 10,
}
