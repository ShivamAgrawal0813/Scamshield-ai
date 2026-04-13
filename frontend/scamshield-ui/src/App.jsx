import React from 'react';
import { Shield, Info, AlertTriangle, CheckCircle, ExternalLink, Copy, ChevronRight, RefreshCw, MessageSquare, Search } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const Header = () => (
  <header className="mb-8 text-center">
    <motion.div 
      initial={{ scale: 0.8, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      className="inline-flex items-center justify-center p-3 bg-blue-600/20 rounded-2xl mb-4 border border-blue-500/30"
    >
      <Shield className="w-8 h-8 text-blue-500" />
    </motion.div>
    <h1 className="text-4xl font-extrabold tracking-tight mb-2 bg-gradient-to-r from-white to-gray-400 bg-clip-text text-transparent">
      ScamShield AI
    </h1>
    <p className="text-gray-400 max-w-md mx-auto">
      India's premier AI-powered fraud protection suite.
    </p>
  </header>
);

const ExampleCarousel = ({ onSelect, mode }) => {
  const examples = mode === 'sms' ? [
    { label: "SBI KYC Update", text: "Your SBI account KYC expired. Update immediately: http://bankverify.com" },
    { label: "Job Offer", text: "Earn 5000 per day work from home part time job apply now http://bit.ly/job-india" },
    { label: "UPI Reward", text: "Congratulations! You have won a cash prize of 10000. Claim now: http://upi-reward.com" },
  ] : [
    { label: "Reporting Cyber Fraud", text: "How can I report a cyber fraud in India?" },
    { label: "KYC Scam Definition", text: "What exactly is a KYC scam?" },
    { label: "Safety Tips", text: "What safety measures should I take against phishing?" }
  ];

  return (
    <div className="mb-6 overflow-x-auto pb-4 -mx-2 hide-scrollbar">
      <div className="flex space-x-3 px-2">
        {examples.map((ex, i) => (
          <button
            key={i}
            onClick={() => onSelect(ex.text)}
            className="whitespace-nowrap px-4 py-2 rounded-full bg-white/5 border border-white/10 hover:bg-white/10 text-sm text-gray-300 transition-colors"
          >
            {ex.label}
          </button>
        ))}
      </div>
    </div>
  );
};

const ResultDisplay = ({ result, loading }) => {
  if (loading) {
    return (
      <div className="mt-8 flex flex-col items-center justify-center py-12 text-gray-400 space-y-4">
        <RefreshCw className="w-10 h-10 animate-spin text-blue-500" />
        <p className="animate-pulse">Consulting AI Models & Knowledge Base...</p>
      </div>
    );
  }

  if (!result) return null;

  const { scam_detected, scam_type, confidence, explanation, advice, reporting, sources, mode, answer } = result;

  return (
    <motion.div 
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="mt-8"
    >
      <div className={`glass-panel p-8 ${scam_detected ? 'border-danger/30' : mode === 'sms' ? 'border-safe/30' : 'border-blue-500/30'}`}>
        
        {mode === 'sms' ? (
          <>
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center space-x-3">
                {scam_detected ? <AlertTriangle className="w-6 h-6 text-danger" /> : <CheckCircle className="w-6 h-6 text-safe" />}
                <span className={`status-badge ${scam_detected ? 'bg-danger/20 text-danger' : 'bg-safe/20 text-safe'}`}>
                  {scam_detected ? 'Scam Detected' : 'Reliable Message'}
                </span>
              </div>
              <div className="text-right">
                <div className="text-xs text-gray-500 uppercase tracking-widest font-bold">Confidence</div>
                <div className="text-xl font-bold">{(confidence * 100).toFixed(1)}%</div>
              </div>
            </div>

            {scam_detected && (
              <div className="mb-8">
                <h3 className="text-xs font-bold text-gray-500 uppercase tracking-widest mb-3">Analysis Findings</h3>
                <div className="text-2xl font-bold mb-4">{scam_type.replace(/_/g, ' ')}</div>
                <ul className="space-y-2">
                  {explanation.map((exp, i) => (
                    <li key={i} className="flex items-start space-x-2 text-gray-300 bg-white/5 p-2 rounded-lg border border-white/5 text-sm">
                      <AlertTriangle className="w-4 h-4 text-warning flex-shrink-0 mt-0.5" />
                      <span>{exp}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </>
        ) : (
          <div className="mb-6">
            <div className="flex items-center space-x-2 mb-4 text-blue-400 border-b border-white/5 pb-4">
              <MessageSquare className="w-5 h-5" />
              <span className="font-bold uppercase tracking-widest text-xs">AI Assistant Response</span>
            </div>
            <p className="text-gray-200 leading-relaxed text-lg italic">"{answer}"</p>
          </div>
        )}

        <div className="grid md:grid-cols-2 gap-8 pt-6 border-t border-white/5">
          <div>
            <h3 className="text-xs font-bold text-blue-400 uppercase tracking-widest mb-3 flex items-center">
              <Shield className="w-4 h-4 mr-2" /> {mode === 'sms' ? 'Safety Advice' : 'Key Guidance'}
            </h3>
            <p className="text-gray-300 text-sm leading-relaxed whitespace-pre-line">{advice}</p>
          </div>
          <div>
            <h3 className="text-xs font-bold text-warning uppercase tracking-widest mb-3 flex items-center">
              <Info className="w-4 h-4 mr-2" /> Reporting Protocol
            </h3>
            <div className="bg-gray-900/50 p-4 rounded-xl border border-white/5">
              <p className="text-gray-300 text-sm leading-relaxed mb-4 whitespace-pre-line">
                {reporting || "Official Reporting: Call 1930 or visit cybercrime.gov.in immediately if you have shared sensitive data."}
              </p>
              <button 
                onClick={() => navigator.clipboard.writeText(reporting || "Report to 1930 / cybercrime.gov.in")}
                className="flex items-center text-[10px] text-blue-400 hover:text-blue-300 transition-colors uppercase font-black"
              >
                <Copy className="w-3 h-3 mr-1" /> Copy Details
              </button>
            </div>
          </div>
        </div>

        {sources?.length > 0 && (
          <div className="mt-8 pt-4 border-t border-white/5 flex flex-wrap gap-2">
             <span className="text-[10px] text-gray-600 uppercase font-black mr-2 mt-1">Grounded Sources:</span>
             {sources.map(s => (
               <span key={s} className="px-2 py-0.5 bg-gray-800 text-gray-500 rounded text-[10px] border border-white/5">{s}</span>
             ))}
          </div>
        )}
      </div>
    </motion.div>
  );
};

export default function App() {
  const [activeTab, setActiveTab] = React.useState('sms'); // 'sms' or 'chat'
  const [inputText, setInputText] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [result, setResult] = React.useState(null);
  const [error, setError] = React.useState(null);

  const handleProcess = async () => {
    if (!inputText.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText, mode: activeTab }),
      });

      if (!response.ok) throw new Error('System unavailable. Please ensure backend is running.');
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-background text-gray-100 font-sans selection:bg-blue-500/30">
      <div className="max-w-4xl mx-auto px-6 py-12 lg:py-20">
        <Header />
        
        <div className="max-w-2xl mx-auto">
          {/* Tabs */}
          <div className="flex p-1 bg-white/5 rounded-2xl mb-8 border border-white/10 w-fit mx-auto">
            <button
              onClick={() => { setActiveTab('sms'); setInputText(''); setResult(null); }}
              className={`flex items-center px-6 py-2.5 rounded-xl text-sm font-bold transition-all relative ${activeTab === 'sms' ? 'text-white' : 'text-gray-500 hover:text-gray-300'}`}
            >
              <Shield className="w-4 h-4 mr-2" />
              Sms Analysis
              {activeTab === 'sms' && <motion.div layoutId="tab" className="absolute inset-0 bg-blue-600 rounded-xl -z-10" />}
            </button>
            <button
              onClick={() => { setActiveTab('chat'); setInputText(''); setResult(null); }}
              className={`flex items-center px-6 py-2.5 rounded-xl text-sm font-bold transition-all relative ${activeTab === 'chat' ? 'text-white' : 'text-gray-500 hover:text-gray-300'}`}
            >
              <MessageSquare className="w-4 h-4 mr-2" />
              Cyber Assistant
              {activeTab === 'chat' && <motion.div layoutId="tab" className="absolute inset-0 bg-blue-600 rounded-xl -z-10" />}
            </button>
          </div>

          <ExampleCarousel mode={activeTab} onSelect={(text) => setInputText(text)} />

          <div className="glass-panel p-6 mb-4 relative group">
            <div className="flex items-center space-x-2 mb-4 text-gray-400">
              {activeTab === 'sms' ? <Search className="w-4 h-4" /> : <MessageSquare className="w-4 h-4" />}
              <span className="text-xs uppercase font-black">{activeTab === 'sms' ? 'Enter SMS for Inspection' : 'Ask a Cybersecurity Question'}</span>
            </div>
            <textarea
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder={activeTab === 'sms' ? "Paste suspicious SMS content here..." : "e.g. How do I identify a phishing link?"}
              className="w-full h-32 md:h-40 bg-transparent resize-none border-none focus:ring-0 text-lg placeholder:text-gray-700 leading-relaxed"
            />
            <div className="flex items-center justify-between pt-4 border-t border-white/5">
              <span className="text-[10px] text-gray-600 uppercase font-bold tracking-tighter">
                {inputText.length} chars
              </span>
              <button
                onClick={handleProcess}
                disabled={loading || !inputText}
                className="btn-primary group-hover:scale-[1.02] transition-transform"
              >
                {activeTab === 'sms' ? 'Analyze Threat' : 'Ask Assistant'}
                <ChevronRight className="w-5 h-5 ml-1 inline" />
              </button>
            </div>
          </div>

          {error && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="p-4 bg-danger/10 border border-danger/20 rounded-xl text-danger text-sm text-center font-bold">
              {error}
            </motion.div>
          )}

          <ResultDisplay result={result} loading={loading} />
        </div>

        <footer className="mt-20 text-center text-gray-600">
          <div className="flex items-center justify-center space-x-6 mb-6 text-xs uppercase font-black tracking-widest">
            <a href="https://cybercrime.gov.in" target="_blank" className="hover:text-blue-400 flex items-center transition-colors">
              I4C Portal <ExternalLink className="w-3 h-3 ml-1" />
            </a>
            <span className="text-white/10">|</span>
            <div className="text-gray-400">
              Helpline 1930
            </div>
          </div>
          <p className="text-[10px] max-w-sm mx-auto opacity-40">
            Powered by Multi-Class Transformers & Grounded RAG Knowledge base. 
            Part of the ScamShield AI initiative.
          </p>
        </footer>
      </div>
    </div>
  );
}
