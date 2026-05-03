from app import db
from flask_login import UserMixin
from datetime import datetime

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    uploads = db.relationship('Upload', backref='user', lazy=True)

class Upload(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    filename = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(10), nullable=False)  # 'audio' or 'image'
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    detection_result = db.Column(db.Text)
    species_detected = db.Column(db.String(255))
    confidence_score = db.Column(db.Float)

class Species(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), unique=True, nullable=False)
    scientific_name = db.Column(db.String(255))
    conservation_status = db.Column(db.String(50))
    description = db.Column(db.Text)
    habitat = db.Column(db.Text)
    threats = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class AnimalSighting(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    species_detected = db.Column(db.String(255), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    google_maps_url = db.Column(db.String(500), nullable=False)
    source = db.Column(db.String(50), default='live_camera')
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)
