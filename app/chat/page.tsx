"use client";

import { useState, useRef, useEffect } from "react";
import { useRouter } from "next/navigation";
import TopNav from "../components/TopNav";
import { getUser, logout, SaarthiUser } from "../lib/auth";
import { cropQuery } from "../lib/mlApi";

type ChatUser = {
  id: string;
  name: string;
  role: "ai" | "vendor" | "transporter";
  status: "online" | "offline" | "busy";
  lastSeen?: string;
  avatar: string;
};

type Message = {
  id: string;
  senderId: string;
  text: string;
  timestamp: string;
};

const CONTACTS: ChatUser[] = [
  { id: "AI", name: "SAARTHI AI Assistant", role: "ai", status: "online", avatar: "AI" },
  { id: "V001", name: "Ramesh Patel", role: "vendor", status: "online", avatar: "RP" },
  { id: "V002", name: "Sunita Devi", role: "vendor", status: "offline", lastSeen: "2h ago", avatar: "SD" },
  { id: "V003", name: "Kiran Farms", role: "vendor", status: "online", avatar: "KF" },
  { id: "T001", name: "Arjun Singh", role: "transporter", status: "online", avatar: "AS" },
  { id: "T002", name: "Mohan Trucks", role: "transporter", status: "busy", avatar: "MT" },
];

const INITIAL_MESSAGES: Record<string, Message[]> = {
  AI: [
    {
      id: "ai-1",
      senderId: "AI",
      text: "Namaste! I am connected to SAARTHI Model 1 (FAISS + Hinglish NLP). Ask me anything like: '10 ton tamatar kahan milega January mein?' or 'Which state has Grade A basmati?'",
      timestamp: "Now",
    },
  ],
  V001: [
    { id: "1", senderId: "V001", text: "Bhai, mera 10 ton wheat ready hai. Kab pickup karoge?", timestamp: "10:30 AM" },
    { id: "2", senderId: "ME", text: "Kal subah 8 baje aa jaunga. Nagpur warehouse confirmed.", timestamp: "10:32 AM" },
  ],
  T001: [
    { id: "1", senderId: "T001", text: "Sir, refrigerated truck available today — 20 MT capacity.", timestamp: "9:00 AM" },
    { id: "2", senderId: "ME", text: "Rate kya hai Nashik se Mumbai tak?", timestamp: "9:05 AM" },
  ],
  V002: [],
  V003: [],
  T002: [],
};

export default function ChatPage() {
  const router = useRouter();
  const [user, setUser] = useState<SaarthiUser | null>(null);
  const [mounted, setMounted] = useState(false);

  const [selectedUser, setSelectedUser] = useState<ChatUser>(CONTACTS[0]);
  const [conversations, setConversations] = useState<Record<string, Message[]>>(INITIAL_MESSAGES);
  const [inputText, setInputText] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [sending, setSending] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMounted(true);
    const existing = getUser();
    if (existing) {
      setUser(existing);
    } else {
      // Allow seamless demo entry without broken redirect loop
      setUser({ id: "DEMO", name: "Guest Explorer", phone: "0000000000", role: "vendor" });
    }
  }, []);

  const messages = conversations[selectedUser.id] ?? [];

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, selectedUser.id]);

  const sendMessage = async () => {
    const text = inputText.trim();
    if (!text || sending) return;
    const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const myMsg: Message = { id: `${Date.now()}`, senderId: "ME", text, timestamp: nowStr };

    setConversations((prev) => ({
      ...prev,
      [selectedUser.id]: [...(prev[selectedUser.id] ?? []), myMsg],
    }));
    setInputText("");

    if (selectedUser.role === "ai") {
      setSending(true);
      try {
        const res = await cropQuery({ question: text, topK: 3 });
        const reply: Message = {
          id: `${Date.now()}-ai`,
          senderId: "AI",
          text: `${res.answer_summary} (${res.backend} · ${res.latency_ms}ms · Intent: ${res.nlp.intent})`,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        };
        setConversations((prev) => ({ ...prev, AI: [...(prev.AI ?? []), reply] }));
      } catch {
        const reply: Message = {
          id: `${Date.now()}-err`,
          senderId: "AI",
          text: "ML API is currently offline. Start FastAPI (`npm run dev:ml`) to query Model 1 live.",
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        };
        setConversations((prev) => ({ ...prev, AI: [...(prev.AI ?? []), reply] }));
      } finally {
        setSending(false);
      }
    }
  };

  const filtered = CONTACTS.filter(
    (c) => c.name.toLowerCase().includes(searchQuery.toLowerCase()) || c.id.toLowerCase().includes(searchQuery.toLowerCase())
  );

  if (!mounted || !user) return null;

  return (
    <div className="flex h-screen flex-col bg-[#050b07] text-emerald-50">
      <TopNav compact />

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar */}
        <aside className="hidden md:flex w-80 shrink-0 flex-col border-r border-emerald-500/15 bg-[#07110b]">
          <div className="border-b border-emerald-500/15 p-4">
            <div className="flex items-center justify-between mb-3">
              <div>
                <div className="text-sm font-semibold text-white">{user.name}</div>
                <div className="text-[11px] text-emerald-400">● Online · {user.id}</div>
              </div>
              <button
                onClick={() => {
                  logout();
                  router.push("/login/supplier");
                }}
                className="rounded-lg border border-white/10 px-2.5 py-1 text-[10px] text-slate-300 hover:border-emerald-400/40 hover:text-white transition"
              >
                Switch Role
              </button>
            </div>
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search contacts..."
              className="w-full rounded-lg border border-emerald-500/20 bg-black/50 px-3 py-2 text-xs text-white outline-none focus:border-emerald-400"
            />
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {filtered.map((c) => {
              const active = selectedUser.id === c.id;
              return (
                <button
                  key={c.id}
                  onClick={() => setSelectedUser(c)}
                  className={`w-full flex items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                    active ? "bg-emerald-500/15 border border-emerald-400/30" : "hover:bg-white/5 border border-transparent"
                  }`}
                >
                  <div
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-xs font-bold text-white ${
                      c.role === "ai"
                        ? "bg-gradient-to-br from-emerald-400 to-cyan-500 text-black"
                        : c.role === "vendor"
                        ? "bg-emerald-700"
                        : "bg-sky-700"
                    }`}
                  >
                    {c.avatar}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-xs font-semibold text-white">{c.name}</div>
                    <div className="text-[10px] text-slate-400">
                      {c.role === "ai" ? "Live Model 1 + Hinglish NLP" : `${c.role.toUpperCase()} · ${c.status}`}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Conversation Pane */}
        <section className="flex flex-1 flex-col overflow-hidden">
          <div className="flex items-center justify-between border-b border-emerald-500/15 bg-[#09140e] px-5 py-3">
            <div>
              <div className="text-sm font-bold text-white">{selectedUser.name}</div>
              <div className="text-[11px] text-emerald-300/80">
                {selectedUser.role === "ai" ? "Powered by FastAPI · FAISS Hybrid Retrieval" : `ID: ${selectedUser.id} · ${selectedUser.status}`}
              </div>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-5 space-y-3">
            {messages.length === 0 ? (
              <div className="py-12 text-center text-xs text-slate-500">No messages yet. Start a conversation below.</div>
            ) : (
              messages.map((m) => {
                const isMe = m.senderId === "ME";
                return (
                  <div key={m.id} className={`flex ${isMe ? "justify-end" : "justify-start"}`}>
                    <div
                      className={`max-w-[75%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed ${
                        isMe
                          ? "bg-emerald-600 text-black font-medium rounded-br-sm"
                          : m.senderId === "AI"
                          ? "border border-emerald-400/25 bg-emerald-950/70 text-emerald-50 rounded-bl-sm"
                          : "bg-white/10 text-white rounded-bl-sm"
                      }`}
                    >
                      <div>{m.text}</div>
                      <div className={`mt-1 text-right text-[10px] ${isMe ? "text-black/60" : "text-slate-400"}`}>
                        {m.timestamp}
                      </div>
                    </div>
                  </div>
                );
              })
            )}
            <div ref={messagesEndRef} />
          </div>

          <div className="border-t border-emerald-500/15 bg-[#09140e] p-4">
            <div className="flex gap-2">
              <input
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && sendMessage()}
                placeholder={
                  selectedUser.role === "ai"
                    ? "Ask in English or Hinglish (e.g. 10 ton pyaaz Nashik March)..."
                    : "Type a message..."
                }
                className="flex-1 rounded-xl border border-emerald-500/25 bg-black/60 px-4 py-2.5 text-sm text-white outline-none focus:border-emerald-400"
              />
              <button
                onClick={sendMessage}
                disabled={sending}
                className="rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-bold text-black hover:bg-emerald-400 disabled:opacity-50 transition"
              >
                {sending ? "..." : "Send"}
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
