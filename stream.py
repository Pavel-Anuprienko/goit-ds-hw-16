import base64
import io
import numpy as np
from PIL import Image
import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from tensorflow import keras
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

cnn_model = keras.models.load_model("cnn_model.h5")
vgg_model = keras.models.load_model("vgg_model.h5")

history_cnn = np.load("history_cnn.npy", allow_pickle=True).item()
history_vgg = np.load("history_vgg.npy", allow_pickle=True).item()

classes = [
"T-shirt/top","Trouser","Pullover","Dress","Coat",
"Sandal","Shirt","Sneaker","Bag","Ankle boot"
]

app = dash.Dash(__name__)

app.layout = html.Div([

    html.H1("Fashion MNIST Classifier"),

    dcc.Dropdown(
        id="model-select",
        options=[
            {"label": "CNN", "value": "cnn"},
            {"label": "VGG16", "value": "vgg"}
        ],
        value="cnn"
    ),

    dcc.Upload(
        id="upload-image",
        children=html.Button("Upload Image"),
        multiple=False
    ),

    html.Div(id="output-image"),

    dcc.Graph(id="probability-graph"),

    dcc.Graph(id="training-graph")

])



def preprocess_cnn(img):

    img = img.convert("L")
    img = img.resize((28,28))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=(0,-1))

    return img


def preprocess_vgg(img):

    img = img.resize((32,32))
    img = np.array(img)

    if img.shape[-1] == 1:
        img = np.repeat(img,3,-1)

    img = np.expand_dims(img,0)


    img = preprocess_input(img.astype("float32"))

    return img


@app.callback(
    [Output("output-image","children"),
     Output("probability-graph","figure"),
     Output("training-graph","figure")],

    [Input("upload-image","contents"),
     Input("model-select","value")]
)

def classify(contents, model_name):

    if contents is None:
        return "", {}, {}

    content_type, content_string = contents.split(",")

    decoded = base64.b64decode(content_string)
    img = Image.open(io.BytesIO(decoded))

    if model_name == "cnn":
        model = cnn_model
        x = preprocess_cnn(img)
        history = history_cnn
    else:
        model = vgg_model
        x = preprocess_vgg(img)
        history = history_vgg

    preds = model.predict(x)[0]

    predicted_class = classes[np.argmax(preds)]


    prob_fig = go.Figure(
        [go.Bar(x=classes, y=preds)]
    )

    prob_fig.update_layout(
        title=f"Prediction: {predicted_class}"
    )


    train_fig = go.Figure()

    train_fig.add_trace(
        go.Scatter(y=history["accuracy"], name="train acc")
    )

    train_fig.add_trace(
        go.Scatter(y=history["val_accuracy"], name="val acc")
    )

    train_fig.update_layout(title="Training Accuracy")

    return html.Img(src=contents, style={"height":"250px"}), prob_fig, train_fig


if __name__ == "__main__":
    app.run(debug=True)