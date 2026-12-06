import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { ArrowDown, ArrowRight, ArrowUp, Compass, MapPin, Plus, Sparkles, X } from 'lucide-react';

const prompts = [
  { label: 'CITY GUIDE', title: 'A weekend in Tokyo', text: 'What are a few must-see places for a weekend in Tokyo?', icon: '01' },
  { label: 'LOCAL FINDS', title: 'Somewhere quieter', text: 'What are some quieter cultural attractions in Kyoto?', icon: '02' },
  { label: 'TRIP INSPIRATION', title: 'Plan an afternoon', text: 'Help me plan a relaxed afternoon exploring New York City.', icon: '03' },
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [failedMessage, setFailedMessage] = useState('');
  const bottom = useRef(null);
  const inputRef = useRef(null);
  const inFlight = useRef(false);

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, loading, error]);
  useEffect(() => { if (!loading && messages.length) inputRef.current?.focus(); }, [loading]);

  async function sendMessage(text) {
    const message = text.trim();
    if (!message || inFlight.current) return;
    inFlight.current = true;
    setError('');
    setFailedMessage('');
    setInput('');
    setMessages((previous) => [...previous, { role: 'user', content: message }]);
    setLoading(true);
    try {
      const response = await fetch('/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, ...(conversationId ? { conversation_id: conversationId } : {}) }),
      });
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      const data = await response.json();
      if (typeof data.response !== 'string' || !data.conversation_id) throw new Error('Unexpected response from the server');
      setConversationId(data.conversation_id);
      setMessages((previous) => [...previous, { role: 'assistant', content: data.response }]);
    } catch {
      setError('The assistant couldn’t respond. Check that the backend is running and review its logs, then try again.');
      setFailedMessage(message);
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  }

  function newConversation() {
    if (inFlight.current) return;
    setMessages([]); setConversationId(null); setInput(''); setError(''); setFailedMessage('');
    inputRef.current?.focus();
  }

  function retry() {
    if (!failedMessage) return;
    setMessages((previous) => previous.slice(0, -1));
    sendMessage(failedMessage);
  }

  return (
    <div className="app-shell">
      <header className="header">
        <div className="brand"><span className="brand-icon"><Compass size={19} strokeWidth={1.7} /></span><span>wayfinder<span className="brand-dot">.</span></span></div>
        <span className="header-caption">YOUR PERSONAL TRAVEL COMPANION</span>
        <button className="new-chat" onClick={newConversation} disabled={loading}><Plus size={16} /> <span>New conversation</span></button>
      </header>
      <main className={`main ${messages.length ? 'has-messages' : ''}`}>
        {messages.length === 0 ? (
          <section className="welcome">
            <div className="eyebrow"><span className="eyebrow-line" /> A LITTLE HELP GETTING THERE</div>
            <div className="intro-row"><div><h1>Where to <em>next?</em></h1><p>Good trips start with a little curiosity. Tell me what you’re dreaming up, and let’s explore the possibilities.</p></div><div className="compass-art" aria-hidden="true"><div className="compass-ring"><Compass size={59} strokeWidth={0.75}/><span>N</span></div><span className="art-caption">MADE FOR THE CURIOUS</span></div></div>
            <div className="suggestions-heading"><span>NOT SURE WHERE TO START?</span><span>A FEW IDEAS <ArrowDown size={12}/></span></div>
            <div className="suggestions">{prompts.map((p) => <button key={p.icon} className="suggestion" onClick={() => sendMessage(p.text)} disabled={loading}><span className="card-top"><span>{p.label}</span><span>{p.icon} / 03</span></span><strong>{p.title}</strong><span className="card-bottom">Explore this idea <ArrowRight size={16}/></span></button>)}</div>
          </section>
        ) : (
          <section className="chat" aria-label="Conversation" aria-live="polite">
            <div className="chat-intro"><span className="eyebrow-line" /> YOUR CONVERSATION <span className="chat-intro-end">A LITTLE SPACE TO EXPLORE</span></div>
            {messages.map((message, index) => <article className={`message ${message.role}`} key={index}><div className="message-avatar">{message.role === 'assistant' ? <Compass size={16}/> : 'Y'}</div><div className="message-body"><div className="message-label">{message.role === 'assistant' ? 'WAYFINDER' : 'YOU'}</div><div className="message-content">{message.role === 'assistant' ? <ReactMarkdown>{message.content}</ReactMarkdown> : <p>{message.content}</p>}</div></div></article>)}
            {loading && <div className="thinking"><Sparkles size={15}/> Finding a little inspiration<span className="dots">...</span></div>}
            {error && <div className="error" role="alert"><span>{error}</span><button onClick={retry}>Try again</button><button aria-label="Dismiss error" onClick={() => { setError(''); setFailedMessage(''); }}><X size={16}/></button></div>}
            <div ref={bottom} />
          </section>
        )}
        <div className="composer-wrap"><form className="composer" onSubmit={(event) => { event.preventDefault(); sendMessage(input); }}><MapPin size={19} className="composer-pin"/><input ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask me anything about your next trip..." aria-label="Your message" disabled={loading}/><button type="submit" disabled={loading || !input.trim()} aria-label="Send message"><ArrowUp size={20}/></button></form><div className="composer-caption"><span>YOUR NEXT ADVENTURE STARTS HERE</span><span>AI CAN MAKE MISTAKES. CHECK IMPORTANT DETAILS.</span></div></div>
      </main>
      <footer><span>© WAYFINDER TRAVEL</span><span>GO SOMEWHERE GOOD <span className="footer-star">✳</span></span></footer>
    </div>
  );
}
