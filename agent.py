import os
import math
import datetime
from typing import TypedDict, List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()



import chromadb

# ─────────────────────────────────────────
#  LLM  (Groq — free tier)
# ─────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY, temperature=0.2)
# ─────────────────────────────────────────
#  EMBEDDER
# ─────────────────────────────────────────
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ─────────────────────────────────────────
#  KNOWLEDGE BASE  (12 physics documents)
# ─────────────────────────────────────────
DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Newton's Laws of Motion",
        "text": (
            "Newton's First Law (Law of Inertia): An object at rest stays at rest, and an object "
            "in motion stays in motion at constant velocity, unless acted upon by a net external force. "
            "Newton's Second Law: The net force acting on an object equals the product of its mass and "
            "acceleration: F = ma. If mass is in kilograms and acceleration in m/s², force is in Newtons. "
            "Newton's Third Law: For every action there is an equal and opposite reaction. When object A "
            "exerts a force on object B, object B exerts an equal and opposite force on object A. "
            "Applications include calculating tension, friction, normal force, and net acceleration in "
            "free-body diagrams. Always identify all forces acting on an object before applying Newton's "
            "second law. Weight W = mg where g = 9.8 m/s²."
        ),
    },
    {
        "id": "doc_002",
        "topic": "Kinematics — Equations of Motion",
        "text": (
            "Kinematics studies motion without considering forces. The four key equations for uniform "
            "acceleration are: (1) v = u + at, (2) s = ut + ½at², (3) v² = u² + 2as, "
            "(4) s = ½(u + v)t. Here u = initial velocity, v = final velocity, a = acceleration, "
            "t = time, s = displacement. For free fall, a = g = 9.8 m/s² downward. "
            "Projectile motion combines horizontal (no acceleration) and vertical (g downward) components. "
            "Range R = u²sin(2θ)/g, Maximum height H = u²sin²(θ)/(2g), Time of flight T = 2u sinθ/g. "
            "Relative velocity: velocity of A relative to B = v_A − v_B. "
            "Average velocity = total displacement / total time. Average speed = total distance / total time."
        ),
    },
    {
        "id": "doc_003",
        "topic": "Work, Energy and Power",
        "text": (
            "Work done by a force: W = F × d × cos(θ), where θ is the angle between force and displacement. "
            "Work is measured in Joules (J). Kinetic Energy: KE = ½mv². "
            "Potential Energy (gravitational): PE = mgh. "
            "Work-Energy Theorem: Net work done on an object equals its change in kinetic energy: W_net = ΔKE. "
            "Conservation of Energy: In an isolated system, total mechanical energy (KE + PE) is constant "
            "when only conservative forces act. Power is the rate of doing work: P = W/t = F × v. "
            "Power is measured in Watts (W). 1 horsepower = 746 W. "
            "Efficiency = (Useful output energy / Total input energy) × 100%."
        ),
    },
    {
        "id": "doc_004",
        "topic": "Gravitation and Gravitational Force",
        "text": (
            "Newton's Law of Universal Gravitation: Every mass attracts every other mass. "
            "F = G × m₁ × m₂ / r², where G = 6.674 × 10⁻¹¹ N m²/kg². "
            "Gravitational acceleration on Earth's surface: g = GM/R² ≈ 9.8 m/s². "
            "Orbital velocity: v = √(GM/r). Escape velocity: v_e = √(2GM/R). "
            "For Earth, escape velocity ≈ 11.2 km/s. "
            "Kepler's Laws: (1) Planets orbit in ellipses with the Sun at one focus. "
            "(2) A line joining the planet and Sun sweeps equal areas in equal times (conservation of angular momentum). "
            "(3) T² ∝ r³ — the square of the orbital period is proportional to the cube of the semi-major axis. "
            "Gravitational potential energy: U = -GMm/r (negative because gravity is attractive)."
        ),
    },
    {
        "id": "doc_005",
        "topic": "Waves and Simple Harmonic Motion",
        "text": (
            "Simple Harmonic Motion (SHM): Restoring force ∝ −displacement. F = −kx (Hooke's Law). "
            "Period of a spring-mass system: T = 2π√(m/k). "
            "Period of a simple pendulum: T = 2π√(L/g) (valid for small angles). "
            "Angular frequency: ω = 2π/T = 2πf. Displacement in SHM: x = A cos(ωt + φ). "
            "Wave speed: v = fλ, where f = frequency, λ = wavelength. "
            "Transverse waves: oscillation perpendicular to propagation (e.g., light, string waves). "
            "Longitudinal waves: oscillation parallel to propagation (e.g., sound). "
            "Sound speed in air at 20°C ≈ 343 m/s. "
            "Doppler Effect: observed frequency f' = f(v ± v_o)/(v ∓ v_s), where v_o = observer speed, v_s = source speed."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Thermodynamics",
        "text": (
            "Zeroth Law: If A is in thermal equilibrium with B, and B with C, then A is in equilibrium with C. "
            "First Law of Thermodynamics: ΔU = Q − W. Change in internal energy = heat added − work done by system. "
            "Second Law: Heat naturally flows from hot to cold. Entropy of an isolated system never decreases. "
            "Carnot Efficiency: η = 1 − T_cold/T_hot (temperatures in Kelvin). "
            "Specific heat capacity: Q = mcΔT. Latent heat: Q = mL (no temperature change during phase transition). "
            "Ideal Gas Law: PV = nRT, where R = 8.314 J/(mol·K). "
            "Boyle's Law: PV = constant (constant T). Charles's Law: V/T = constant (constant P). "
            "RMS speed of gas molecules: v_rms = √(3RT/M), where M = molar mass."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Electrostatics and Electric Field",
        "text": (
            "Coulomb's Law: F = kq₁q₂/r², k = 9 × 10⁹ N m²/C². "
            "Electric field E = F/q = kQ/r² (field due to a point charge). "
            "Electric potential V = kQ/r. Potential energy U = qV. "
            "Capacitance: C = Q/V. For a parallel plate capacitor: C = ε₀A/d. "
            "ε₀ = 8.85 × 10⁻¹² F/m. Energy stored in a capacitor: U = ½CV² = Q²/(2C). "
            "Gauss's Law: Electric flux Φ = Q_enclosed/ε₀. "
            "Electric field inside a conductor is zero. "
            "Conductors: charges reside on surface. Insulators: charges stay where placed. "
            "Dielectric constant κ increases capacitance: C = κε₀A/d."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Current Electricity and Circuits",
        "text": (
            "Ohm's Law: V = IR, where V = voltage (V), I = current (A), R = resistance (Ω). "
            "Resistivity: R = ρL/A. Resistors in series: R_total = R₁ + R₂ + ... "
            "Resistors in parallel: 1/R_total = 1/R₁ + 1/R₂ + ... "
            "Power dissipated: P = VI = I²R = V²/R. "
            "Kirchhoff's Voltage Law (KVL): Sum of voltages around any closed loop = 0. "
            "Kirchhoff's Current Law (KCL): Sum of currents entering a node = sum leaving. "
            "EMF and internal resistance: V_terminal = EMF − Ir. "
            "Capacitors in series: 1/C_total = 1/C₁ + 1/C₂. "
            "Capacitors in parallel: C_total = C₁ + C₂. "
            "RC circuit time constant: τ = RC. Charge: q(t) = Q(1 − e^(−t/τ))."
        ),
    },
    {
        "id": "doc_009",
        "topic": "Magnetism and Electromagnetic Induction",
        "text": (
            "Magnetic force on a moving charge: F = qv × B (cross product). |F| = qvB sinθ. "
            "Magnetic force on a current-carrying wire: F = IL × B. |F| = BIL sinθ. "
            "Biot-Savart Law gives the magnetic field due to a current element. "
            "Magnetic field inside a solenoid: B = μ₀nI, where n = turns per unit length. "
            "Faraday's Law of Induction: EMF = −dΦ/dt (Φ = magnetic flux = B·A). "
            "Lenz's Law: Induced current opposes the change in flux. "
            "Self-inductance: EMF = −L dI/dt. Inductor energy: U = ½LI². "
            "Transformer: V₁/V₂ = N₁/N₂. Step-up transformer increases voltage, step-down decreases it. "
            "μ₀ = 4π × 10⁻⁷ T·m/A."
        ),
    },
    {
        "id": "doc_010",
        "topic": "Optics — Ray and Wave",
        "text": (
            "Reflection: angle of incidence = angle of reflection. "
            "Refraction: Snell's Law: n₁ sin θ₁ = n₂ sin θ₂. "
            "Refractive index n = c/v, where c = 3 × 10⁸ m/s. "
            "Critical angle: sin(θ_c) = n₂/n₁ (for total internal reflection). "
            "Mirror equation: 1/f = 1/v + 1/u. Magnification m = −v/u. "
            "Lens equation: 1/f = 1/v − 1/u (sign convention matters). "
            "Convex lens: converging, f > 0. Concave lens: diverging, f < 0. "
            "Young's Double Slit: fringe width β = λD/d. "
            "Diffraction grating: d sinθ = mλ. "
            "Interference: constructive when path difference = mλ; destructive when = (m+½)λ. "
            "Polarisation occurs only in transverse waves."
        ),
    },
    {
        "id": "doc_011",
        "topic": "Modern Physics — Photoelectric Effect and Quantum",
        "text": (
            "Photoelectric Effect: Light consists of photons, each with energy E = hf = hc/λ. "
            "h = 6.626 × 10⁻³⁴ J·s (Planck's constant). "
            "Work function φ: minimum energy to eject an electron. "
            "Maximum KE of ejected electron: KE_max = hf − φ. "
            "Threshold frequency: f₀ = φ/h. "
            "de Broglie wavelength: λ = h/mv (wave-particle duality). "
            "Bohr's model: Electron orbits have quantised angular momentum L = nħ. "
            "Energy levels of hydrogen: E_n = −13.6/n² eV. "
            "Radioactive decay: N = N₀ e^(−λt). Half-life: t½ = 0.693/λ. "
            "Mass-energy equivalence: E = mc². "
            "Nuclear fission releases energy by splitting heavy nuclei; fusion by combining light nuclei."
        ),
    },
    {
        "id": "doc_012",
        "topic": "Rotational Motion and Angular Momentum",
        "text": (
            "Angular displacement θ (radians), angular velocity ω = dθ/dt, angular acceleration α = dω/dt. "
            "Kinematic equations for rotation mirror linear ones: ω = ω₀ + αt, θ = ω₀t + ½αt². "
            "Torque: τ = r × F = Iα. Moment of inertia I = Σmr². "
            "For solid sphere: I = 2/5 MR². For rod about centre: I = 1/12 ML². "
            "For disk about centre: I = ½MR². "
            "Angular momentum: L = Iω. Conservation of angular momentum: L = constant when τ_net = 0. "
            "Rotational KE = ½Iω². "
            "Rolling without slipping: v = Rω. Total KE = ½mv² + ½Iω². "
            "Parallel axis theorem: I = I_cm + Md²."
        ),
    },
]

# ─────────────────────────────────────────
#  BUILD CHROMADB
# ─────────────────────────────────────────
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("physics_kb")

collection.add(
    ids=[d["id"] for d in DOCUMENTS],
    documents=[d["text"] for d in DOCUMENTS],
    embeddings=[embedder.encode(d["text"]).tolist() for d in DOCUMENTS],
    metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
)
print(f"✅ Knowledge base ready — {len(DOCUMENTS)} documents loaded.")


# ─────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────
class PhysicsState(TypedDict):
    question: str
    messages: List[dict]          # conversation history
    route: str                    # "retrieve" | "tool" | "memory_only"
    retrieved: str                # retrieved KB context
    sources: List[str]            # topic names from retrieval
    tool_result: str              # result from tool node
    answer: str                   # final answer
    faithfulness: float           # 0.0 – 1.0
    eval_retries: int             # retry counter (max 2)
    user_name: Optional[str]      # remembered from conversation


# ─────────────────────────────────────────
#  TOOL — Calculator + DateTime
# ─────────────────────────────────────────
def physics_tool(expression: str) -> str:
    """Safe physics calculator. Returns result as string, never raises."""
    try:
        expr = expression.strip().lower()
        # datetime queries
        if any(kw in expr for kw in ["date", "time", "today", "now"]):
            now = datetime.datetime.now()
            return f"Current date and time: {now.strftime('%A, %d %B %Y, %H:%M:%S')}"
        # math evaluation — safe subset
        safe_names = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        safe_names.update({"abs": abs, "round": round, "pow": pow})
        result = eval(expression, {"__builtins__": {}}, safe_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculator error: {str(e)}. Please rephrase the expression."


# ─────────────────────────────────────────
#  NODES
# ─────────────────────────────────────────

def memory_node(state: PhysicsState) -> PhysicsState:
    """Append question to history; extract user name; apply sliding window."""
    msgs = state.get("messages", [])
    msgs.append({"role": "user", "content": state["question"]})
    msgs = msgs[-8:]  # sliding window
    # extract name
    user_name = state.get("user_name")
    q_lower = state["question"].lower()
    if "my name is" in q_lower:
        parts = q_lower.split("my name is")
        candidate = parts[-1].strip().split()[0].capitalize()
        if len(candidate) > 1:
            user_name = candidate
    return {**state, "messages": msgs, "user_name": user_name}


def router_node(state: PhysicsState) -> PhysicsState:
    """Decide route: retrieve / tool / memory_only."""
    prompt = f"""You are a router for a Physics Study Buddy AI.
Based on the student question, decide the BEST route.

Routes:
- retrieve: question is about a physics concept, topic, formula, law, theory, problem explanation
- tool: question requires a numerical calculation/formula evaluation, or asks for the current date/time
- memory_only: question is a greeting, thanks, or casual chat not requiring physics knowledge

Student question: {state["question"]}

Reply with EXACTLY one word: retrieve OR tool OR memory_only"""
    response = llm.invoke([HumanMessage(content=prompt)])
    route = response.content.strip().lower()
    if route not in ("retrieve", "tool", "memory_only"):
        route = "retrieve"
    return {**state, "route": route}


def retrieval_node(state: PhysicsState) -> PhysicsState:
    """Embed question, query ChromaDB, return top-3 chunks."""
    q_embedding = embedder.encode(state["question"]).tolist()
    results = collection.query(query_embeddings=[q_embedding], n_results=3)
    chunks = results["documents"][0]
    topics = [m["topic"] for m in results["metadatas"][0]]
    context = "\n\n".join(
        [f"[{topic}]\n{chunk}" for topic, chunk in zip(topics, chunks)]
    )
    return {**state, "retrieved": context, "sources": topics}


def skip_retrieval_node(state: PhysicsState) -> PhysicsState:
    return {**state, "retrieved": "", "sources": []}


def tool_node(state: PhysicsState) -> PhysicsState:
    """Run the physics calculator / datetime tool."""
    result = physics_tool(state["question"])
    return {**state, "tool_result": result, "retrieved": "", "sources": ["Calculator/DateTime Tool"]}


def answer_node(state: PhysicsState) -> PhysicsState:
    """Generate a final answer grounded in retrieved context or tool result."""
    name_prefix = f"The student's name is {state['user_name']}. " if state.get("user_name") else ""
    retries = state.get("eval_retries", 0)

    context_section = ""
    if state.get("retrieved"):
        context_section = f"\n\nKNOWLEDGE BASE CONTEXT:\n{state['retrieved']}"
    if state.get("tool_result"):
        context_section += f"\n\nTOOL RESULT:\n{state['tool_result']}"

    retry_instruction = ""
    if retries > 0:
        retry_instruction = (
            "\nIMPORTANT: Your previous answer scored low on faithfulness. "
            "Stay strictly within the provided context. Do not add any information not present above."
        )

    history_text = ""
    for m in state.get("messages", [])[-6:]:
        role = "Student" if m["role"] == "user" else "Assistant"
        history_text += f"{role}: {m['content']}\n"

    system_prompt = f"""You are a friendly and knowledgeable Physics Study Buddy for B.Tech students.
{name_prefix}
RULES:
1. Answer ONLY using the provided context below. Do not fabricate formulas or facts.
2. If the context does not contain enough information, say: "I don't have enough information on that topic in my knowledge base. Please ask your professor or refer to your textbook."
3. Use clear, step-by-step explanations. Show formulas clearly.
4. Be encouraging and supportive — you're helping a student learn.
5. If a student seems confused, offer to explain in a simpler way.
{retry_instruction}
{context_section}

CONVERSATION HISTORY:
{history_text}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["question"]),
    ])
    return {**state, "answer": response.content.strip()}


def eval_node(state: PhysicsState) -> PhysicsState:
    """Score faithfulness 0.0–1.0; if < 0.7 and retries < 2, trigger retry."""
    if not state.get("retrieved") and not state.get("tool_result"):
        return {**state, "faithfulness": 1.0}

    prompt = f"""You are a faithfulness evaluator.
Context provided:
{state.get('retrieved', '')}
{state.get('tool_result', '')}

Answer given:
{state['answer']}

Score how faithfully the answer sticks to the context above.
1.0 = perfectly faithful, 0.0 = completely hallucinated.
Reply with ONLY a decimal number between 0.0 and 1.0."""
    response = llm.invoke([HumanMessage(content=prompt)])
    try:
        score = float(response.content.strip())
        score = max(0.0, min(1.0, score))
    except ValueError:
        score = 0.8
    retries = state.get("eval_retries", 0) + 1
    print(f"   [eval] faithfulness={score:.2f}  retries={retries}")
    return {**state, "faithfulness": score, "eval_retries": retries}


def save_node(state: PhysicsState) -> PhysicsState:
    """Append assistant answer to message history."""
    msgs = state.get("messages", [])
    msgs.append({"role": "assistant", "content": state["answer"]})
    return {**state, "messages": msgs}


# ─────────────────────────────────────────
#  CONDITIONAL EDGE FUNCTIONS
# ─────────────────────────────────────────
def route_decision(state: PhysicsState) -> str:
    r = state.get("route", "retrieve")
    if r == "tool":
        return "tool"
    if r == "memory_only":
        return "skip"
    return "retrieve"


def eval_decision(state: PhysicsState) -> str:
    score = state.get("faithfulness", 1.0)
    retries = state.get("eval_retries", 0)
    if score < 0.7 and retries < 2:
        return "answer"   # retry
    return "save"


# ─────────────────────────────────────────
#  GRAPH ASSEMBLY
# ─────────────────────────────────────────
def build_graph():
    graph = StateGraph(PhysicsState)

    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_retrieval_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges("router", route_decision, {
        "retrieve": "retrieve",
        "tool": "tool",
        "skip": "skip",
    })
    graph.add_edge("retrieve", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("answer", "eval")
    graph.add_conditional_edges("eval", eval_decision, {
        "answer": "answer",
        "save": "save",
    })
    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    print("✅ Graph compiled successfully.")
    return app


app = build_graph()


# ─────────────────────────────────────────
#  HELPER FUNCTION
# ─────────────────────────────────────────
def ask(question: str, thread_id: str = "default") -> dict:
    """Invoke the agent and return the full state."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: PhysicsState = {
        "question": question,
        "messages": [],
        "route": "",
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 1.0,
        "eval_retries": 0,
        "user_name": None,
    }
    result = app.invoke(initial_state, config=config)
    return result
