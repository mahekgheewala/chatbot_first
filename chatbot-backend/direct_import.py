"""
Direct database import script
Imports website data directly into PostgreSQL
"""

import json
import logging
from datetime import datetime
from sqlalchemy.orm import Session
from database_models import DatabaseManager, Page, ContentChunk

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load converted data
with open('data/scraped/website_pages.json', 'r', encoding='utf-8') as f:
    pages_data = json.load(f)

# Initialize database
database_url = 'postgresql://chatbot_user:password123@localhost/chatbot_db'
db_manager = DatabaseManager(database_url=database_url)
session = db_manager.get_session()

try:
    imported_count = 0
    chunk_count = 0
    
    for page_data in pages_data:
        try:
            url = page_data.get('url')
            title = page_data.get('title')
            description = page_data.get('description', '')[:500]
            content = page_data.get('content', '')
            
            # Check if page already exists
            existing_page = session.query(Page).filter(Page.url == url).first()
            
            if existing_page:
                logger.info(f"Updating: {title}")
                existing_page.title = title
                existing_page.description = description
                existing_page.last_scraped = datetime.utcnow()
                existing_page.status = 'active'
            else:
                logger.info(f"Importing: {title}")
                page = Page(
                    url=url,
                    title=title,
                    description=description,
                    page_type='general',
                    last_scraped=datetime.utcnow(),
                    scraping_success=True,
                    status='active'
                )
                session.add(page)
                session.flush()
                imported_count += 1
                existing_page = page
            
            # Import content chunks from sections
            sections = page_data.get('sections', [])
            for section_idx, section in enumerate(sections):
                heading = section.get('heading', '')
                section_content_list = section.get('content', [])
                
                for content_idx, content_item in enumerate(section_content_list):
                    chunk_text = ''
                    if content_item.get('type') == 'text':
                        chunk_text = content_item.get('text', '')
                    elif content_item.get('type') == 'list':
                        chunk_text = ' '.join(content_item.get('items', []))
                    
                    if chunk_text.strip():
                        chunk = ContentChunk(
                            page_id=existing_page.id,
                            section_heading=heading,
                            content_text=chunk_text[:2000],
                            chunk_index=section_idx * 100 + content_idx,
                            source_type='web_scrape'
                        )
                        session.add(chunk)
                        chunk_count += 1
        
        except Exception as e:
            logger.error(f"Error importing page {page_data.get('title')}: {e}")
            continue
    
    # Commit all changes
    session.commit()
    
    logger.info("\n" + "="*60)
    logger.info("IMPORT COMPLETED SUCCESSFULLY")
    logger.info("="*60)
    logger.info(f"Pages imported:       {imported_count}")
    logger.info(f"Content chunks:       {chunk_count}")
    logger.info(f"Total records:        {imported_count + chunk_count}")
    logger.info("="*60)

except Exception as e:
    session.rollback()
    logger.error(f"Fatal error: {e}", exc_info=True)

finally:
    db_manager.close_session(session)
