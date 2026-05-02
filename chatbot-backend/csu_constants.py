"""
CSU System Constants

PURPOSE:
    This file contains identifiers, keywords, and classification labels 
    used by the CSU chatbot pipeline for routing and filtering.

IMPORTANT:
    This file contains IDENTIFIERS for logic, NOT business data.
    Actual company data like phone numbers, office addresses, and 
    email addresses MUST NOT be added here. They belong in chunk.json.
"""

# Product identifiers used for filtering and intent mapping
CSU_PRODUCT_NAMES = [
    'cxo map', 
    'cxo risk', 
    'cxo training', 
    'soc central', 
    'dlp', 
    'gap analysis', 
    'phishsh', 
    'datafortress',
    'phishshield'
]

# Service-related keywords used for filtering and intent mapping
CSU_SERVICE_KEYWORDS = [
    'advisory', 
    'assessment', 
    'training', 
    'consulting', 
    'managed',
    'managed service',
    'cyber-soc', 
    'awareness', 
    'awareness program',
    'phishing simulation',
    'penetration', 
    'audit', 
    'implementation',
    'monitoring'
]

# Contact-related keywords for identifying static information requests
CSU_CONTACT_KEYWORDS = [
    'contact', 
    'phone', 
    'email', 
    'address', 
    'office', 
    'location', 
    'support', 
    'reach', 
    'call', 
    'inquir',
    'hours'
]
