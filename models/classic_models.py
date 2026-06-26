import torch
import torch.nn as nn


class CNNRegModel(nn.Module):
    def __init__(self, input_size, num_classes, dropout_rate=0.5):
        super(CNNRegModel, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=4, stride=1, padding=1), # in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1), # in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(32 * ((input_size-1) // 4), num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.dropout(out.view(out.size(0), -1))  # Apply dropout after flattening
        out = self.fc1(out)
        return out

class LSTMRegModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(LSTMRegModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


class MLPRegModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout_rate=0.3):
        super(MLPRegModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size[0])
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_size[1], num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = self.fc3(out)
        return out


# CNN Model for binary classification
class CNNClassModel(nn.Module):
    def __init__(self, input_size, dropout_rate=0.5):
        super(CNNClassModel, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(32 * ((input_size-1) // 4), 1)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.dropout(out.view(out.size(0), -1))  # Apply dropout after flattening
        out = self.fc1(out)
        return torch.sigmoid(out)

# LSTM Model for binary classification
class LSTMClassModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate=0.5):
        super(LSTMClassModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout_rate,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return torch.sigmoid(out)

# MLP Model for binary classification
class MLPClassModelSingleInput(nn.Module):
    def __init__(self, input_size, hidden_size, dropout_rate=0.3):
        super(MLPClassModelSingleInput, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size[0])
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        self.dropout = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_size[1], 1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc3(out)
        return torch.sigmoid(out)

class MLPClassModelFourClass(nn.Module):
    def __init__(self, input_size, hidden_size, dropout_rate=0.3):
        super(MLPClassModelFourClass, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size[0])
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        self.dropout = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_size[1], 4)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc3(out)  # Output layer with 4 units
        return torch.softmax(out, dim=-1)



class MLPClassModelTwoInputs(nn.Module):
    def __init__(self, input_size, hidden_size, dropout_rate=0.3):
        super(MLPClassModelTwoInputs, self).__init__()
        # Define shared layers for both inputs
        self.fc1 = nn.Linear(input_size, hidden_size[0])
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        self.fc3 = nn.Linear(hidden_size[1], 1)  # Output a single value (e.g., binary label)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x1, x2):
        # print("x1 shape:", x1.shape)
        # print("x2 shape:", x2.shape)

        out1 = self.fc1(x1)
        out1 = self.relu(out1)
        out1 = self.fc2(out1)
        out1 = self.relu(out1)
        out1 = self.dropout(out1)
        out1 = self.fc3(out1)

        # print("out1 shape:", out1.shape)

        out2 = self.fc1(x2)
        out2 = self.relu(out2)
        out2 = self.fc2(out2)
        out2 = self.relu(out2)
        out2 = self.dropout(out2)
        out2 = self.fc3(out2)

        # print("out2 shape:", out2.shape)

        out = out1 + out2  # or torch.cat(out1, out2)
        # print("final output shape:", out.shape)

        return torch.sigmoid(out)


class MLPClassModelWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, dropout_rate=0.3, num_heads=1):
        super(MLPClassModelWithAttention, self).__init__()

        # Define shared attention layers for both inputs
        self.attn_fc1 = nn.Linear(input_size, hidden_size[0])  # Fully connected layer 1
        self.attn_fc2 = nn.Linear(hidden_size[0], hidden_size[1])  # Fully connected layer 2
        self.fc_out = nn.Linear(hidden_size[1], 1)  # Output a single value (e.g., binary label)

        self.relu = nn.ReLU()

        # Dropout layer
        self.dropout = nn.Dropout(dropout_rate)

        # Multi-head attention layer
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size[1], num_heads=num_heads, batch_first=True)

    def forward(self, x):
        # x shape: [batch_size, n, input_size]
        # Here n is the number of windows, and input_size is 76 (for each window)

        # Apply the first fully connected layer to each window (time step)
        x = self.attn_fc1(x)
        x = self.relu(x)
        x = self.attn_fc2(x)
        x = self.relu(x)

        # Apply multi-head attention over the windows (time steps)
        attn_output, _ = self.attn(x, x, x)  # Attention over the n windows

        # Use the last output (after attention) for classification
        out = self.fc_out(attn_output[:, -1, :])  # Using the last time step output (last window)

        # Apply dropout and output the result
        out = self.dropout(out)
        return torch.sigmoid(out)



