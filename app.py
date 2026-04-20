from flask import Flask, render_template, request
import os
import cv2
from vehicle_detection import detect_vehicles

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            # Save uploaded file
            filename = file.filename
            filepath = os.path.join('static/uploads', filename)
            file.save(filepath)
            
            # Process image
            img = cv2.imread(filepath)
            processed_img = detect_vehicles(img)
            output_path = os.path.join('static/uploads', 'processed_' + filename)
            cv2.imwrite(output_path, processed_img)
            
            return render_template('index.html', 
                                 original=filename,
                                 processed='processed_' + filename)
    
    return render_template('index.html')

if __name__ == '__main__':
    os.makedirs('static/uploads', exist_ok=True)
    app.run(debug=True)
