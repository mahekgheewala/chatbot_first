import React, { useState, useRef, useEffect } from 'react';
import { MessageCircle, X, Send, Bot, User, Sparkles, ChevronDown, Trash2 } from 'lucide-react';
import './Chatbot.css';
import { ChatService, quickReplies } from '../../services/chatService';

/**
 * Message interface representing a single message in the chat
 * Supports bot responses with sources and confidence scores
 * OPTIMIZATION C: Includes query_type for response formatting
 */
interface Message {
  id: number;
  text: string;
  sender: 'user' | 'bot' | 'system';
  timestamp: Date;
  isTyping?: boolean;
  sources?: string[];
  confidence?: number;
  query_type?: string;  // OPTIMIZATION C: 'contact', 'product', 'procedural', 'factual'
  error?: boolean;
  errorType?: 'network' | 'timeout' | 'server' | 'parse';
  retryable?: boolean;
}

/**
 * Chatbot Component: Main RAG-powered chat interface
 * 
 * Features:
 * - Floating chat widget with minimizable window
 * - Real-time message display with typing indicator
 * - Session-based conversation persistence
 * - Source attribution for AI answers
 * - Quick reply buttons for common queries
 * - Error handling and recovery
 * 
 * Note: No rule-based logic here. All responses come from FastAPI backend via ChatService.
 */
const Chatbot: React.FC = () => {
  // UI State
  const [isOpen, setIsOpen] = useState(false);
  const [isMinimized, setIsMinimized] = useState(false);
  const [isWarmingUp, setIsWarmingUp] = useState(false);
  const [warmupComplete, setWarmupComplete] = useState(false);

  // Message State
  const [messages, setMessages] = useState<Message[]>([
    {
      id: 1,
      text: "Hello! 👋 Welcome to CSU. I'm your virtual assistant powered by AI. How can I help you today?",
      sender: 'bot',
      timestamp: new Date(),
    }
  ]);
  const [inputValue, setInputValue] = useState('');
  const [currentBotMessageId, setCurrentBotMessageId] = useState<number | null>(null);

  // Request State (STEP 6: Loading States)
  const [isLoading, setIsLoading] = useState(false);
  const [lastMessageId, setLastMessageId] = useState<number | null>(null);

  // Refs for DOM interaction
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const requestTimeoutRef = useRef<NodeJS.Timeout | null>(null);

  /**
   * Scrolls to the bottom of the message list
   */
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  /**
   * STEP 11: Auto-scroll when messages change
   * Smooth scroll to bottom when new messages arrive
   */
  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  /**
   * STEP 11: Focus input when chat opens
   * Improves UX by allowing immediate typing
   */
  useEffect(() => {
    if (isOpen && inputRef.current) {
      inputRef.current.focus();
      // Trigger model warmup when chatbot opens
      triggerWarmup();
    }
  }, [isOpen]);

  /**
   * Trigger model warmup and poll for status
   */
  const triggerWarmup = async () => {
    setIsWarmingUp(true);
    try {
      // Check current warmup status
      const status = await ChatService.getWarmupStatus();
      if (status.warmup_complete) {
        setWarmupComplete(true);
        setIsWarmingUp(false);
        return;
      }

      if (!status.warmup_in_progress) {
        // Trigger warmup if not already running
        await ChatService.warmupModel();
      }

      // Poll for warmup completion (max 5 polls = 10 seconds)
      let polls = 0;
      const pollInterval = setInterval(async () => {
        polls++;
        const newStatus = await ChatService.getWarmupStatus();
        if (newStatus.warmup_complete || polls >= 5) {
          setWarmupComplete(newStatus.warmup_complete);
          setIsWarmingUp(false);
          clearInterval(pollInterval);
        }
      }, 2000);
    } catch (error) {
      console.warn('Warmup trigger failed:', error);
      setIsWarmingUp(false);
    }
  };

  /**
   * STEP 11: Cleanup timeout on unmount
   * Prevents memory leaks from unfired timeouts
   */
  useEffect(() => {
    return () => {
      if (requestTimeoutRef.current) {
        clearTimeout(requestTimeoutRef.current);
      }
    };
  }, []);

  /**
   * STEP 5: Enhanced Message Send Function with Streaming
   * 
   * Flow:
   * 1. Validate and get user message
   * 2. Add user message to chat (optimistic UI)
   * 3. Clear input and show loading
   * 4. Create empty bot message for streaming
   * 5. Call API service with streaming callback
   * 6. Accumulate response chunks in real-time (typing effect)
   * 7. Finalize bot message when stream ends
   * 8. Hide loading indicator
   * 9. Scroll to bottom
   * 
   * STEP 6: Loading States
   * - Show typing indicator while waiting
   * - Disable input during request
   * - Disable send button during request
   * 
   * STEP 7: Error Handling
   * - Network errors: "Backend not running"
   * - Timeout errors: "Response too slow"
   * - Server errors: "Backend encountered error"
   * - Parse errors: "Invalid response format"
   */
  const handleSendMessage = async (text?: string) => {
    // STEP 5.1: Validate and get message
    const messageText = text || inputValue.trim();
    if (!messageText) return;

    // STEP 5.2: Add user message immediately (optimistic UI)
    const userMessageId = Date.now();
    const userMessage: Message = {
      id: userMessageId,
      text: messageText,
      sender: 'user',
      timestamp: new Date(),
    };
    setMessages(prev => [...prev, userMessage]);
    setLastMessageId(userMessageId);

    // STEP 5.3: Clear input and show loading
    setInputValue('');
    setIsLoading(true);

    // STEP 5.4: Create empty bot message for streaming
    const botMessageId = userMessageId + 1;
    const initialBotMessage: Message = {
      id: botMessageId,
      text: '',
      sender: 'bot',
      timestamp: new Date(),
      isTyping: true,
      sources: [],
      confidence: 0,
      error: false
    };
    setMessages(prev => [...prev, initialBotMessage]);
    setCurrentBotMessageId(botMessageId);

    // STEP 5.5: Call API with streaming callback
    try {
      let accumulatedText = '';

      // Streaming callback - called for each chunk received
      const onChunk = (chunk: string) => {
        accumulatedText += chunk;

        // Update the bot message in real-time with streaming text
        setMessages(prev =>
          prev.map(msg =>
            msg.id === botMessageId
              ? { ...msg, text: accumulatedText }
              : msg
          )
        );
      };

      // Use ChatService's streaming method (600-second timeout)
      const responseData = await ChatService.sendMessage(messageText, onChunk);

      // STEP 5.6: Finalize bot response with metadata
      const finalBotMessage: Message = {
        id: botMessageId,
        text: responseData.response,
        sender: 'bot',
        timestamp: new Date(),
        sources: responseData.sources,
        confidence: responseData.confidence,
        isTyping: false,
        error: false,
        query_type: responseData.query_type  // OPTIMIZATION C: Include query type for conditional formatting
      };

      setMessages(prev =>
        prev.map(msg =>
          msg.id === botMessageId ? finalBotMessage : msg
        )
      );

    } catch (error: any) {
      // STEP 7: Error Handling
      console.error("Chat error:", error);
      console.error("Error details:", {
        name: error?.name,
        message: error?.message,
        code: error?.code
      });

      let errorMessage: Message;
      let errorType: 'network' | 'timeout' | 'server' | 'parse' = 'server';
      let userFacingMessage = '';

      // Determine error type and user-friendly message
      if (error.name === 'AbortError' || error.message?.includes('timeout')) {
        // STEP 7: Timeout Error
        errorType = 'timeout';
        userFacingMessage = "⏱️ The chatbot is taking too long to respond. It might be processing a complex question. Please try again.";
      } else if (error.message && error.message.includes('Failed to fetch')) {
        // STEP 7: Network Error
        errorType = 'network';
        userFacingMessage = "🚫 Unable to connect to the chatbot. Please make sure:\n• The backend server is running\n• You have internet connection\n• Try refreshing the page";
      } else if (error.message && error.message.includes('CORS')) {
        // STEP 7: CORS Error
        errorType = 'server';
        userFacingMessage = "🔒 Connection blocked by security policy. Please contact the administrator.";
      } else if (error.message && error.message.includes('HTTP')) {
        // STEP 7: HTTP/Server Error
        errorType = 'server';
        userFacingMessage = "❌ The chatbot encountered an error. Please try again in a moment.";
      } else {
        // Generic error
        errorType = 'parse';
        userFacingMessage = "⚠️ An unexpected error occurred: " + (error.message || 'Unknown error');
      }

      // Replace with error message
      setMessages(prev =>
        prev.map(msg =>
          msg.id === botMessageId
            ? {
              id: botMessageId,
              text: userFacingMessage,
              sender: 'system',
              timestamp: new Date(),
              error: true,
              errorType: errorType,
              isTyping: false,
              retryable: true
            }
            : msg
        )
      );
    } finally {
      // STEP 5.7-5.8: Hide loading and cleanup
      setIsLoading(false);
      setCurrentBotMessageId(null);
      if (requestTimeoutRef.current) {
        clearTimeout(requestTimeoutRef.current);
      }
    }

    // STEP 5.10: Scroll to bottom will happen via useEffect on messages change
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  /**
   * Clears the chat history and starts a new conversation
   * Resets session ID to start fresh session
   */
  const handleClearChat = () => {
    if (window.confirm('Are you sure you want to clear the chat history?')) {
      ChatService.clearSession();
      setMessages([
        {
          id: 1,
          text: "Hello! 👋 Welcome to CSU. I'm your virtual assistant powered by AI. How can I help you today?",
          sender: 'bot',
          timestamp: new Date(),
        }
      ]);
      setInputValue('');
      setIsLoading(false);
      setLastMessageId(null);
    }
  };

  const toggleChat = () => {
    if (isMinimized) {
      setIsMinimized(false);
    } else {
      setIsOpen(!isOpen);
    }
  };

  /**
   * STEP 7: Retry handler for failed messages
   * Resends the original user message
   */
  const handleRetry = (originalMessageText: string) => {
    // Remove the error message
    setMessages(prev =>
      prev.filter(msg => msg.sender !== 'system' || !msg.error)
    );
    // Resend the message
    handleSendMessage(originalMessageText);
  };

  /**
   * STEP 8: Format message text for better display
   * Handles:
   * - Line breaks (\n)
   * - Bold text (**text**)
   * - Numbered and bulleted lists
   * - Paragraph spacing
   */
  const formatMessage = (text: string) => {
    // Split by paragraph breaks first
    const paragraphs = text.split(/\n\n+/);

    return (
      <>
        {paragraphs.map((paragraph, pIdx) => {
          // Split by single line breaks
          const lines = paragraph.split('\n');

          return (
            <div key={pIdx} style={{ marginBottom: pIdx < paragraphs.length - 1 ? '12px' : '0' }}>
              {lines.map((line, lIdx) => {
                // Strip Markdown header hashes manually so they don't appear as text
                let cleanLine = line.replace(/^#{1,6}\s*/, '');
                
                // Parse bold and links safely without split capturing
                const parts = [];
                const regex = /\*\*[^*]+\*\*|\[(?:[^\]]+)\]\((?:[^)]+)\)/g;
                let lastIndex = 0;
                let match;
                
                while ((match = regex.exec(cleanLine)) !== null) {
                  // Push text before match
                  if (match.index > lastIndex) {
                    parts.push(cleanLine.substring(lastIndex, match.index));
                  }
                  
                  const matchedText = match[0];
                  if (matchedText.startsWith('**') && matchedText.endsWith('**')) {
                    parts.push(<strong key={lastIndex + "-bold"}>{matchedText.slice(2, -2)}</strong>);
                  } else if (matchedText.startsWith('[')) {
                    const labelMatch = matchedText.match(/\[([^\]]+)\]/);
                    const urlMatch = matchedText.match(/\(([^)]+)\)/);
                    if (labelMatch && urlMatch) {
                      parts.push(
                        <a key={lastIndex + "-link"} href={urlMatch[1]} target="_blank" rel="noopener noreferrer" style={{ color: 'var(--chatbot-accent)', textDecoration: 'underline' }}>
                          {labelMatch[1]}
                        </a>
                      );
                    } else {
                      parts.push(matchedText);
                    }
                  }
                  lastIndex = regex.lastIndex;
                }
                
                // Push remaining text
                if (lastIndex < cleanLine.length) {
                  parts.push(cleanLine.substring(lastIndex));
                }
                
                return (
                  <div key={lIdx} style={{ marginBottom: lIdx < lines.length - 1 ? '6px' : '0' }}>
                    {parts.length > 0 ? parts : cleanLine}
                  </div>
                );
              })}
            </div>
          );
        })}
      </>
    );
  };

  /**
   * STEP 8: Render source citations for bot responses
   * Shows clickable links to pages used to generate response
   * Format: 📚 Sources: [link1] [link2]
   */
  const renderSources = (sources?: string[]) => {
    if (!sources || sources.length === 0) return null;

    // Remove duplicates and limit to 5 sources
    const uniqueSources = Array.from(new Set(sources)).slice(0, 5);

    return (
      <div className="chatbot-sources">
        <p className="chatbot-sources__label">📚 Sources:</p>
        <ul className="chatbot-sources__list">
          {uniqueSources.map((source, index) => {
            // Extract readable label from URL
            let label = source;
            try {
              const url = new URL(source, window.location.origin);
              const path = url.pathname;
              label = path === '/' ? 'Home' : path.split('/').filter(Boolean).pop() || 'Page';
            } catch {
              label = source.startsWith('/') ? source.substring(1) || 'Home' : source;
            }

            return (
              <li key={index} className="chatbot-sources__item">
                <a
                  href={source}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="chatbot-sources__link"
                  title={source}
                >
                  {label}
                </a>
              </li>
            );
          })}
        </ul>
      </div>
    );
  };

  return (
    <>
      {/* Chat Widget Button */}
      <button
        onClick={toggleChat}
        className={`chatbot-toggle ${isOpen ? 'chatbot-toggle--open' : ''}`}
        aria-label={isOpen ? 'Close chat' : 'Open chat'}
      >
        <div className="chatbot-toggle__inner">
          {isOpen ? (
            <X size={24} className="chatbot-toggle__icon" />
          ) : (
            <>
              <MessageCircle size={24} className="chatbot-toggle__icon" />
              <span className="chatbot-toggle__pulse"></span>
            </>
          )}
        </div>
      </button>

      {/* Chat Window */}
      <div className={`chatbot-window ${isOpen ? 'chatbot-window--open' : ''} ${isMinimized ? 'chatbot-window--minimized' : ''}`}>
        {/* Header */}
        <div className="chatbot-header">
          <div className="chatbot-header__info">
            <div className="chatbot-header__avatar">
              <Bot size={20} />
              <span className="chatbot-header__status"></span>
            </div>
            <div className="chatbot-header__text">
              <h3 className="chatbot-header__title">CSU Assistant</h3>
              <p className="chatbot-header__subtitle">
                <Sparkles size={12} className="inline mr-1" />
                Always here to help
              </p>
            </div>
          </div>
          <div className="chatbot-header__actions">
            <button
              onClick={handleClearChat}
              className="chatbot-header__btn"
              title="Clear chat history and start new conversation"
              aria-label="Clear chat"
            >
              <Trash2 size={18} />
            </button>
            <button
              onClick={() => setIsMinimized(!isMinimized)}
              className="chatbot-header__btn"
              aria-label={isMinimized ? 'Expand' : 'Minimize'}
            >
              <ChevronDown size={18} className={isMinimized ? 'rotate-180' : ''} />
            </button>
            <button
              onClick={() => setIsOpen(false)}
              className="chatbot-header__btn"
              aria-label="Close chat"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Messages */}
        {!isMinimized && (
          <>
            <div className="chatbot-messages">
              {messages.map((message, index) => {
                // Find the previous user message for retry functionality
                let previousUserMessage = '';
                if (message.error && message.retryable) {
                  for (let i = index - 1; i >= 0; i--) {
                    if (messages[i].sender === 'user') {
                      previousUserMessage = messages[i].text;
                      break;
                    }
                  }
                }

                return (
                  <div
                    key={message.id}
                    className={`chatbot-message chatbot-message--${message.sender} ${message.error ? 'chatbot-message--error' : ''} ${message.sender === 'bot' && message.query_type ? `chatbot-message--${message.query_type}` : ''}`}
                  >
                    <div className="chatbot-message__avatar">
                      {message.sender === 'user' ? (
                        <User size={14} />
                      ) : message.sender === 'system' ? (
                        <span className="chatbot-system-icon">⚠️</span>
                      ) : (
                        <Bot size={14} />
                      )}
                    </div>
                    <div className="chatbot-message__content">
                      <div className={`chatbot-message__bubble ${message.error ? 'chatbot-message__bubble--error' : ''}`}>
                        {formatMessage(message.text)}
                      </div>

                      {/* STEP 7: Retry button for error messages */}
                      {message.error && message.retryable && (
                        <button
                          onClick={() => handleRetry(previousUserMessage)}
                          className="chatbot-message__retry"
                          title="Retry this request"
                        >
                          🔄 Retry
                        </button>
                      )}

                      {/* Show sources for bot messages */}
                      {message.sender === 'bot' && message.sources && (
                        renderSources(message.sources)
                      )}

                      <span className="chatbot-message__time">
                        {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                  </div>
                );
              })}

              {/* STEP 6: Typing Indicator - Show when loading */}
              {isLoading && (
                <div className="chatbot-message chatbot-message--bot chatbot-message--typing">
                  <div className="chatbot-message__avatar">
                    <Bot size={14} />
                  </div>
                  <div className="chatbot-message__content">
                    <div className="chatbot-typing">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>

            {/* Quick Replies */}
            <div className="chatbot-quick-replies">
              {quickReplies.map((reply, index) => (
                <button
                  key={index}
                  onClick={() => handleSendMessage(reply.query)}
                  disabled={isLoading}
                  className="chatbot-quick-reply"
                  title={isLoading ? 'Waiting for response...' : ''}
                >
                  {reply.text}
                </button>
              ))}
            </div>

            {/* Input Area - STEP 6: Disable during loading */}
            <div className="chatbot-input">
              <input
                ref={inputRef}
                type="text"
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyPress={handleKeyPress}
                placeholder={isLoading ? 'Waiting for response...' : 'Type your message...'}
                disabled={isLoading}
                className="chatbot-input__field"
              />
              <button
                onClick={() => handleSendMessage()}
                disabled={!inputValue.trim() || isLoading}
                className="chatbot-input__send"
                aria-label="Send message"
                title={isLoading ? 'Waiting for AI response...' : 'Send message'}
              >
                <Send size={18} />
              </button>
            </div>
          </>
        )}
      </div>
    </>
  );
};

export default Chatbot;
