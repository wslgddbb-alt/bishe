import os
import glob
import io
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
import mysql.connector
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# Database configuration
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'fruit_quality_db'
}

# Ensure uploads directory exists
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize YOLO model (use latest trained best.pt if available)
best_models = glob.glob('runs/**/weights/best.pt', recursive=True)
MODEL_PATH = max(best_models, key=os.path.getmtime) if best_models else 'yolov8n.pt'
try:
    if os.path.exists(MODEL_PATH):
        print(f"Loading model: {MODEL_PATH}")
        model = YOLO(MODEL_PATH)
    else:
        print("Model file not found. Running in mock mode.")
        model = None
except:
    model = None

def get_db_connection():
    return mysql.connector.connect(**db_config)

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s", (username, password))
        user = cursor.fetchone()
        if user:
            return jsonify({'success': True, 'user': {'id': user['id'], 'username': user['username'], 'role': user['role']}})
        return jsonify({'success': False, 'message': 'Invalid credentials'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/api/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    role = 'user'
    if not username or not password:
        return jsonify({'success': False, 'message': '用户名和密码不能为空'})
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id FROM users WHERE username=%s", (username,))
        existed = cursor.fetchone()
        if existed:
            return jsonify({'success': False, 'message': '用户名已存在'})
        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (%s, %s, %s)",
            (username, password, role)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return jsonify({'success': True, 'user': {'id': user_id, 'username': username, 'role': role}})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/api/upload', methods=['POST'])
def upload_and_detect():
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': 'No image provided'})
    
    file = request.files['image']
    user_id = request.form.get('user_id', 1)
    
    if file.filename == '':
        return jsonify({'success': False, 'message': 'Empty filename'})
        
    filename = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + file.filename
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Image preprocessing (OpenCV)
    img = cv2.imread(filepath)
    # Denoising
    img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    # Save preprocessed image
    preprocessed_path = os.path.join(app.config['UPLOAD_FOLDER'], "pre_" + filename)
    cv2.imwrite(preprocessed_path, img)
    annotated_filename = "ann_" + filename
    annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
    
    # Inference
    fruit_type = "Unknown"
    defect_type = "None"
    quality_level = "合格"
    confidence = 0.0
    
    if model:
        results = model(preprocessed_path)
        plotted = results[0].plot()
        cv2.imwrite(annotated_path, plotted)
        if len(results) > 0 and len(results[0].boxes) > 0:
            box = results[0].boxes[0]
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            
            # Use model class names if available
            class_name = model.names[cls_id] if hasattr(model, 'names') else str(cls_id)
            
            # Simple heuristic mapping for demo if trained model has 6 classes
            if 'Rotten' in class_name:
                defect_type = 'Rotten'
                quality_level = '不合格'
                fruit_type = class_name.replace('Rotten ', '')
            elif 'Fresh' in class_name:
                defect_type = 'None'
                quality_level = '优质'
                fruit_type = class_name.replace('Fresh ', '')
            else:
                fruit_type = class_name
                quality_level = '合格'
    else:
        import random
        fruit_type = random.choice(['Apples', 'Banana', 'Oranges'])
        is_fresh = random.choice([True, False])
        if is_fresh:
            defect_type = 'None'
            quality_level = '优质'
        else:
            defect_type = 'Rotten'
            quality_level = '不合格'
        confidence = round(random.uniform(0.7, 0.99), 2)
        cv2.imwrite(annotated_path, img)
    
    # Save record to DB
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO records (user_id, image_path, fruit_type, defect_type, quality_level, confidence) VALUES (%s, %s, %s, %s, %s, %s)",
            (user_id, preprocessed_path, fruit_type, defect_type, quality_level, confidence)
        )
        conn.commit()
    except Exception as e:
        print("DB Error:", e)
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()
            
    return jsonify({
        'success': True,
        'result': {
            'fruit_type': fruit_type,
            'defect_type': defect_type,
            'quality_level': quality_level,
            'confidence': confidence,
            'image_url': f'/uploads/pre_{filename}',
            'original_image_url': f'/uploads/{filename}',
            'annotated_image_url': f'/uploads/{annotated_filename}'
        }
    })

@app.route('/api/records', methods=['GET'])
def get_records():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT r.*, u.username FROM records r LEFT JOIN users u ON r.user_id = u.id ORDER BY r.created_at DESC")
        records = cursor.fetchall()
        return jsonify({'success': True, 'records': records})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/api/records/export', methods=['GET'])
def export_records():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT r.id, u.username, r.fruit_type, r.defect_type, r.quality_level, r.confidence, r.created_at FROM records r LEFT JOIN users u ON r.user_id = u.id ORDER BY r.id ASC")
        records = cursor.fetchall()
        df = pd.DataFrame(records)
        if not df.empty:
            df.rename(columns={
                'id': '记录ID',
                'username': '用户',
                'fruit_type': '水果类别',
                'defect_type': '缺陷类型',
                'quality_level': '品质等级',
                'confidence': '置信度',
                'created_at': '检测时间'
            }, inplace=True)
        output = io.BytesIO()
        filename = f"识别记录_{datetime.now().strftime('%Y%m%d%H%M%S')}.xlsx"
        try:
            df.to_excel(output, index=False, engine='openpyxl')
            output.seek(0)
            return send_file(
                output,
                as_attachment=True,
                download_name=filename,
                mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
            )
        except Exception:
            csv_output = io.BytesIO(df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'))
            csv_output.seek(0)
            return send_file(
                csv_output,
                as_attachment=True,
                download_name=filename.replace('.xlsx', '.csv'),
                mimetype='text/csv; charset=utf-8'
            )
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/api/stats', methods=['GET'])
def get_stats():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("SELECT quality_level, COUNT(*) as count FROM records GROUP BY quality_level")
        quality_dist = cursor.fetchall()
        
        cursor.execute("SELECT fruit_type, COUNT(*) as count FROM records GROUP BY fruit_type")
        fruit_dist = cursor.fetchall()
        
        return jsonify({
            'success': True, 
            'quality_dist': quality_dist,
            'fruit_dist': fruit_dist
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/uploads/<path:filename>')
def serve_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
