from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Float, Boolean, ForeignKey, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./chatbot_knowledge.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class PageMetadata(Base):
    __tablename__ = "pages"

    id = Column(Integer, primary_key=True, index=True)
    url = Column(String, unique=True, index=True)
    last_modified = Column(String, nullable=True) # From sitemap
    content_hash = Column(String, nullable=True)   # For backup verification
    last_checked = Column(DateTime, default=datetime.utcnow)
    last_scraped = Column(DateTime, nullable=True)
    scraped_content_path = Column(String, nullable=True) # Path to JSON file
    last_error = Column(Text, nullable=True)
    status = Column(String, default="active") # active, archived, changed, error, scraped

class ImageMetadata(Base):
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, index=True)
    url = Column(String, unique=True, index=True)  # Image URL
    source_page_url = Column(String, index=True)   # Page where image was found
    alt_text = Column(Text, nullable=True)         # Alt text attribute
    width = Column(Integer, nullable=True)         # Image width
    height = Column(Integer, nullable=True)        # Image height
    filename = Column(String, nullable=True)       # Extracted filename
    file_extension = Column(String, nullable=True) # File extension (jpg, png, etc)
    css_classes = Column(Text, nullable=True)      # CSV of CSS classes
    surrounding_text = Column(Text, nullable=True) # Context text
    parent_element = Column(String, nullable=True) # HTML parent tag (header, footer, etc)
    figcaption = Column(Text, nullable=True)       # Caption if in <figure>
    is_responsive_source = Column(Boolean, default=False)  # From <picture> srcset
    classification = Column(String, default="uncertain")   # decorative, text, meaningful, uncertain
    confidence = Column(Float, default=0.0)        # Confidence score (0-1)
    processing_status = Column(String, default="pending")  # pending, downloaded, failed, completed, ocr_complete, ocr_failed
    local_path = Column(String, nullable=True)     # Path to downloaded image
    file_size = Column(Integer, nullable=True)     # Size in bytes
    discovered_date = Column(DateTime, default=datetime.utcnow)
    last_checked = Column(DateTime, default=datetime.utcnow)
    last_error = Column(Text, nullable=True)       # Error message if failed
    
    # STEP 7: OCR Processing Fields (Step 7.9: Structured JSON Storage)
    ocr_metadata = Column(JSON, nullable=True)     # OCR results stored as JSON
                                                   # Contains: {text, confidence, quality_tier, detected_language,
                                                   #            text_length, word_count, preprocessing_steps, processed_date}

class ImageClassificationLog(Base):
    __tablename__ = "image_classification_logs"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("images.id"), index=True)
    original_classification = Column(String)       # Initial classification
    revised_classification = Column(String, nullable=True)  # If manually corrected
    reason = Column(Text, nullable=True)           # Reason for classification
    classifier_version = Column(String)            # Version of classifier used
    created_date = Column(DateTime, default=datetime.utcnow)

def init_db():
    Base.metadata.create_all(bind=engine)
