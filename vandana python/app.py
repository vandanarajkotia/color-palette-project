from flask import Flask, render_template, request
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

app = Flask(__name__)

def rgb_to_hex(rgb):
    return '#%02x%02x%02x' % tuple(rgb)

def get_colors(image, num_colors=10):
    image = image.resize((200, 200))  # speed optimization
    data = np.array(image)
    data = data.reshape((-1, 3))

    kmeans = KMeans(n_clusters=num_colors)
    kmeans.fit(data)

    colors = kmeans.cluster_centers_.astype(int)
    return [rgb_to_hex(color) for color in colors]

@app.route('/', methods=['GET', 'POST'])
def index():
    colors = []
    if request.method == 'POST':
        file = request.files['image']
        image = Image.open(file)
        colors = get_colors(image)
    return render_template('index.html', colors=colors)

if __name__ == '__main__':
    app.run(debug=True)