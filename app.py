# File: app.py (Virtual Lab A* Search - Single File Version)

import streamlit as st
import pandas as pd
import time
import heapq # Untuk Priority Queue
import matplotlib.pyplot as plt
import networkx as nx 
import random

# List global untuk menyimpan riwayat langkah
HISTORY = []

# =================================================================
# --- FUNGSI ALGORITMA A* SEARCH ---
# =================================================================

def a_star_search(graph, heuristic, start_node, goal_node):
    """
    Mengimplementasikan A* Search.
    Graph: {simpul: {neighbor: cost, ...}}
    Heuristic: {simpul: estimasi_ke_goal}
    """
    global HISTORY
    HISTORY = []

    # Priority Queue: (f_score, simpul, g_score, jalur)
    # f_score = g_score + h_score
    priority_queue = [(heuristic.get(start_node, 0), start_node, 0, [start_node])]
    
    # Dictionary untuk menyimpan g_score terendah yang ditemukan sejauh ini ke setiap simpul
    g_score = {start_node: 0}
    
    # Catat status awal
    HISTORY.append({
        'action': f"Mulai A* Search dari '{start_node}' ke '{goal_node}'.",
        'queue': list(priority_queue),
        'g_score': g_score.copy(),
        'expanded': None,
        'status': 'Mulai'
    })

    while priority_queue:
        # Ambil simpul dengan f_score terendah dari antrian
        f_cost, current_node, current_g, current_path = heapq.heappop(priority_queue)

        # Catat simpul yang sedang diekspansi
        current_h = heuristic.get(current_node, 0)
        HISTORY.append({
            'action': f"Ekspansi simpul '{current_node}'. f(n)={f_cost}, g(n)={current_g}, h(n)={current_h}.",
            'queue': list(priority_queue),
            'g_score': g_score.copy(),
            'expanded': current_node,
            'path': current_path,
            'status': 'Ekspansi'
        })
        
        # Jika simpul saat ini adalah simpul tujuan
        if current_node == goal_node:
            HISTORY.append({
                'action': f"Tujuan '{goal_node}' DITEMUKAN dengan biaya g(n) total {current_g}.",
                'queue': list(priority_queue),
                'g_score': g_score.copy(),
                'expanded': current_node,
                'path': current_path,
                'cost': current_g,
                'status': 'Ditemukan'
            })
            return current_path, current_g, HISTORY

        # Jelajahi tetangga
        if current_node in graph:
            for neighbor, cost in graph[current_node].items():
                new_g_score = current_g + cost
                
                # Periksa apakah jalur baru lebih baik (g_score lebih rendah)
                if neighbor not in g_score or new_g_score < g_score[neighbor]:
                    
                    # Update g_score dan hitung f_score baru
                    g_score[neighbor] = new_g_score
                    h_score = heuristic.get(neighbor, 0)
                    new_f_score = new_g_score + h_score
                    
                    new_path = current_path + [neighbor]
                    
                    # Tambahkan ke antrian prioritas
                    heapq.heappush(priority_queue, (new_f_score, neighbor, new_g_score, new_path))
                    
                    HISTORY.append({
                        'action': f"Memperbarui jalur ke '{neighbor}'. f(n) baru: {new_f_score}.",
                        'queue': list(priority_queue),
                        'g_score': g_score.copy(),
                        'expanded': current_node,
                        'path': new_path,
                        'status': 'Update'
                    })

    # Jika antrian kosong dan tujuan tidak ditemukan
    HISTORY.append({
        'action': f"Antrian kosong. Tujuan '{goal_node}' tidak terjangkau dari '{start_node}'.",
        'queue': list(priority_queue),
        'g_score': g_score.copy(),
        'expanded': None,
        'status': 'Gagal'
    })
    return None, 0, HISTORY

# =================================================================
# --- KONFIGURASI DAN STREAMLIT APP ---
# =================================================================

st.set_page_config(
    page_title="Virtual Lab: A* Search",
    layout="wide"
)

st.title("🌟 Virtual Lab: A* Search Interaktif")
st.markdown("### Menemukan Jalur Optimal Menggunakan Heuristik")


st.sidebar.header("Konfigurasi Graf, Heuristik, dan Pencarian")

# Contoh Graf
default_graph_str = """
S: A=1, B=4
A: B=2, C=5
B: C=2, D=3
C: E=3, G=4
D: G=1
E: G=1
"""
input_graph_str = st.sidebar.text_area(
    "1. Definisi Graf (Simpul: Tetangga=Biaya,...)", 
    default_graph_str, height=180
)

# Contoh Heuristik (h(n))
default_heuristic_str = """
S=7
A=6
B=4
C=2
D=1
E=1
G=0
"""
input_heuristic_str = st.sidebar.text_area(
    "2. Heuristik h(n) (Format: Simpul=Estimasi)", 
    default_heuristic_str, height=150
)

# Parsing Graf dan Heuristik
try:
    graph_data = {}
    nodes = set()
    edges = set()
    
    # Parsing Graf
    for line in input_graph_str.strip().split('\n'):
        if ':' in line:
            parent, neighbors_str = line.split(':', 1)
            parent = parent.strip()
            nodes.add(parent)
            graph_data[parent] = {}
            
            for neighbor_cost in neighbors_str.split(','):
                parts = neighbor_cost.strip().split('=')
                if len(parts) == 2:
                    neighbor = parts[0].strip()
                    cost = int(parts[1].strip())
                    nodes.add(neighbor)
                    graph_data[parent][neighbor] = cost
                    edges.add((parent, neighbor, cost))

    all_nodes = sorted(list(nodes))
    if not all_nodes:
        st.error("Graf tidak valid atau kosong.")
        st.stop()

    # Parsing Heuristik
    heuristic_data = {}
    for line in input_heuristic_str.strip().split('\n'):
        if '=' in line:
            parts = line.split('=')
            if len(parts) == 2:
                node = parts[0].strip()
                h_value = int(parts[1].strip())
                heuristic_data[node] = h_value

    # Ambil simpul awal dan tujuan
    default_start = 'S'
    default_goal = 'G'
    
    start_node = st.sidebar.selectbox("Simpul Awal (Start):", all_nodes, index=all_nodes.index(default_start) if default_start in all_nodes else 0)
    goal_node = st.sidebar.selectbox("Simpul Tujuan (Goal):", all_nodes, index=all_nodes.index(default_goal) if default_goal in all_nodes else (len(all_nodes)-1))

    speed = st.sidebar.slider("Kecepatan Simulasi (detik)", 0.1, 2.0, 0.5)

except Exception as e:
    st.error(f"Kesalahan parsing data: {e}")
    st.stop()


# --- Fungsi Plot Graf (NetworkX + Matplotlib) ---
def plot_graph(graph_edges, all_nodes_list, path_found=None, expanded_node=None, g_score_dict=None, heuristic_dict=None):
    
    G = nx.DiGraph()
    G.add_nodes_from(all_nodes_list)
    G.add_weighted_edges_from(graph_edges)
    
    # Layout untuk posisi node
    try:
        # Gunakan seed yang sama untuk layout yang konsisten
        pos = nx.spring_layout(G, seed=42) 
    except:
        pos = nx.random_layout(G)
        
    fig, ax = plt.subplots(figsize=(10, 6))

    # Warna Node Default: Abu-abu Muda
    node_colors = ['#cccccc'] * len(all_nodes_list)
    node_map = {node: idx for idx, node in enumerate(all_nodes_list)}
    
    # Warna Edge Default: Abu-abu
    edge_colors = ['#888888'] * len(G.edges())
    
    # 1. Menandai Simpul yang Diekspansi (Orange)
    if expanded_node and expanded_node in node_map:
        node_colors[node_map[expanded_node]] = '#FF9900' 
    
    # 2. Menandai Jalur yang Ditemukan (Hijau)
    if path_found and len(path_found) > 1:
        path_edges = list(zip(path_found, path_found[1:]))
        
        for node in path_found:
             if node in node_map:
                 node_colors[node_map[node]] = '#6AA84F' 
                 
        for i, edge in enumerate(G.edges()):
            if (edge[0], edge[1]) in path_edges:
                edge_colors[i] = '#6AA84F'

    # 3. Menandai Start (Biru) dan Goal (Ungu)
    if start_node in node_map:
        node_colors[node_map[start_node]] = '#4A86E8' 
    if goal_node in node_map:
        node_colors[node_map[goal_node]] = '#8E44AD' 
        
    # --- Gambar Graf ---
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=2, arrows=True, arrowsize=20, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)

    # Label Biaya Tepi (Weight - Merah)
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', ax=ax)

    # Label G-Score dan F-Score (Biru)
    if g_score_dict and heuristic_dict:
        score_labels = {}
        for node in G.nodes():
            g = g_score_dict.get(node, '∞')
            h = heuristic_dict.get(node, '?')
            f = g + h if isinstance(g, int) and isinstance(h, int) else '?'
            
            score_labels[node] = f"g:{g}, h:{h}, f:{f}"
            
        # Geser posisi label biaya ke bawah sedikit
        cost_pos = {k: [v[0], v[1] - 0.05] for k, v in pos.items()}
        nx.draw_networkx_labels(G, cost_pos, labels=score_labels, font_size=8, font_color='blue', ax=ax)

    ax.set_title("A* Search Traversal", fontsize=14)
    ax.axis('off')
    
    plt.close(fig) 
    return fig


# --- Visualisasi Utama ---
st.markdown("---")
st.subheader("Visualisasi A* Search")
st.write(f"Mencari jalur dari **{start_node}** ke **{goal_node}** menggunakan Heuristik $h(n)$")

# Konversi edges dari dict graf ke list (untuk NetworkX)
graph_edges_list = [(u, v, d) for u, neighbors in graph_data.items() for v, d in neighbors.items()]

if st.button("Mulai Simulasi A* Search"):
    
    path, cost, history = a_star_search(graph_data, heuristic_data, start_node, goal_node)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        vis_placeholder = st.empty()
        status_placeholder = st.empty() 
    with col2:
        table_placeholder = st.empty()
    
    final_path = None
    final_cost = 0
    
    # --- Loop Simulasi ---
    for step, state in enumerate(history):
        status = state['status']
        action = state['action']
        
        expanded_node = state.get('expanded')
        g_score = state.get('g_score')
        current_path = state.get('path')
        
        if status == 'Ditemukan':
            final_path = state.get('path')
            final_cost = state.get('cost')
        
        # --- Tampilkan Grafik (Matplotlib/NetworkX) ---
        path_to_plot = final_path if final_path else current_path
        
        fig_mpl = plot_graph(
            graph_edges_list, 
            all_nodes, 
            path_found=path_to_plot, 
            expanded_node=expanded_node,
            g_score_dict=g_score,
            heuristic_dict=heuristic_data
        )

        with vis_placeholder.container():
            st.pyplot(fig_mpl, clear_figure=True)
        
        # --- TABEL DATA PENDUKUNG ---
        with table_placeholder.container():
             st.markdown("##### Antrian Prioritas dan Skor")
             
             # Format Priority Queue
             pq_data = state['queue']
             # Format PQ columns: (f_score, simpul, g_score, jalur)
             pq_df = pd.DataFrame(pq_data, columns=['f(n)', 'Simpul', 'g(n)', 'Jalur'])
             st.dataframe(pq_df.sort_values(by='f(n)'), hide_index=True)
             
             # Format G-Score
             mc_df = pd.DataFrame(g_score.items(), columns=['Simpul', 'g(n) Aktual'])
             st.dataframe(mc_df, hide_index=True)


        with status_placeholder.container():
            if status == 'Ditemukan':
                st.success(f"**Langkah ke-{step+1}** | **Status:** {status}")
            elif status == 'Gagal':
                st.error(f"**Langkah ke-{step+1}** | **Status:** {status}")
            else:
                 st.info(f"**Langkah ke-{step+1}** | **Status:** {status}")
            st.caption(action)

        time.sleep(speed)

    # --- Hasil Akhir Final ---
    st.markdown("---")
    if final_path:
        st.balloons()
        st.success(f"**Pencarian Tuntas!**")
        st.write(f"Jalur Biaya Terendah DITEMUKAN: **{' -> '.join(final_path)}**")
        st.write(f"Total Biaya $g(n)$ Akhir: **{final_cost}**")
    else:
        st.error(f"**Pencarian Tuntas!**")
        st.write("Simpul Tujuan tidak dapat dijangkau.")
    
    st.info(f"Algoritma A* Search selesai dalam **{len(history)}** langkah.")
