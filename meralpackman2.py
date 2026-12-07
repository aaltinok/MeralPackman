import streamlit as st
import numpy as np
import random
import time
from collections import deque
import sqlite3
import json
import os
from io import BytesIO
import base64
import pandas as pd
import math


# ============================================
# MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ
# Maze Chase Game - TEK DOSYA TAM SÜRÜM
# ============================================

# ============================================
# YARDIMCI FONKSİYONLAR (EN ÖNCE TANIMLA)
# ============================================

def save_high_score():
    try:
        os.makedirs('data', exist_ok=True)
        with open('data/high_score.json', 'w') as f:
            json.dump({'score': st.session_state.high_score, 'name': st.session_state.high_score_name}, f)
    except:
        pass

def load_high_score():
    try:
        if os.path.exists('data/high_score.json'):
            with open('data/high_score.json', 'r') as f:
                data = json.load(f)
                st.session_state.high_score = data.get('score', 0)
                st.session_state.high_score_name = data.get('name', '')
    except:
        pass

def init_database():
    if not st.session_state.db_initialized:
        try:
            os.makedirs('data', exist_ok=True)
            conn = sqlite3.connect('data/maze_chase.db')
            c = conn.cursor()
            c.execute('''CREATE TABLE IF NOT EXISTS scores
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          player_name TEXT,
                          score INTEGER,
                          grid_size INTEGER,
                          difficulty TEXT,
                          timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
            conn.commit()
            conn.close()
            st.session_state.db_initialized = True
        except:
            pass

def save_score(player_name, score, grid_size, difficulty):
    try:
        conn = sqlite3.connect('data/maze_chase.db')
        c = conn.cursor()
        c.execute("INSERT INTO scores (player_name, score, grid_size, difficulty) VALUES (?, ?, ?, ?)",
                  (player_name, score, grid_size, difficulty))
        conn.commit()
        conn.close()
        return True
    except:
        return False

def get_leaderboard(limit=10):
    try:
        conn = sqlite3.connect('data/maze_chase.db')
        df = pd.read_sql_query(f"SELECT player_name, score, grid_size, difficulty, timestamp FROM scores ORDER BY score DESC LIMIT {limit}", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


def init_session_state():
    if 'game_initialized' not in st.session_state:
        st.session_state.game_initialized = False
        st.session_state.show_doodle = True
        st.session_state.show_tutorial = True
        st.session_state.game_mode = 'classic'
        st.session_state.grid_size = 12
        st.session_state.ai_difficulty = 'Medium (Chase Player)'
        st.session_state.game_speed = 0.3
        st.session_state.camera_angle = 0
        st.session_state.weather_effect = 'clear'
        st.session_state.color_palette = 'MERAL Doodle'
        st.session_state.player_name = "Meral Robotik"
        st.session_state.score = 0
        st.session_state.lives = 3
        st.session_state.level = 1
        st.session_state.level_progress = 0
        st.session_state.combo_counter = 0
        st.session_state.combo_multiplier = 1
        st.session_state.ghosts_eaten = 0
        st.session_state.move_counter = 0
        st.session_state.total_dots_collected = 0
        st.session_state.paused = False
        st.session_state.game_over = False
        st.session_state.game_won = False
        st.session_state.power_mode = False
        st.session_state.power_timer = 0.0
        st.session_state.shield = False
        st.session_state.magnet = False
        st.session_state.double_points = False
        st.session_state.screen_shake = 0
        st.session_state.audio_enabled = True
        st.session_state.particle_effects = True
        st.session_state.background_music = False
        st.session_state.music_volume = 0.5
        st.session_state.sfx_volume = 0.7
        st.session_state.ghost_scatter_mode = False
        st.session_state.ghost_scatter_timer = 0
        st.session_state.fruit_spawned = False
        st.session_state.fruit_position = None
        st.session_state.fruit_type = None
        st.session_state.fruit_timer = 0
        st.session_state.fruit_value = 0
        st.session_state.bonus_dot_positions = []
        st.session_state.notifications = []
        st.session_state.particles = []
        st.session_state.power_ups = []
        st.session_state.special_items = []
        st.session_state.event_active = False
        st.session_state.event_timer = 0
        st.session_state.special_events = []
        st.session_state.star_field = []
        st.session_state.achievements = {
            'first_dot': False, 'ghost_hunter': False, 'speed_demon': False,
            'marathon': False, 'perfect_game': False, 'level_master': False
        }
        st.session_state.leaderboard = []
        st.session_state.high_score = 0
        st.session_state.high_score_name = ""
        st.session_state.pacman_direction = 'right'
        st.session_state.pacman_mouth_open = True
        st.session_state.pacman_mouth_timer = 0
        st.session_state.pacman_death_animation = False
        st.session_state.pacman_death_timer = 0
        st.session_state.start_animation = False
        st.session_state.start_timer = 0
        st.session_state.start_text = ""
        st.session_state.show_level_up = False
        st.session_state.level_up_timer = 0
        st.session_state.show_score_animation = False
        st.session_state.score_animation_text = ""
        st.session_state.score_animation_timer = 0
        st.session_state.pause_menu_active = False
        st.session_state.ghost_wave_offset = 0
        st.session_state.wakka_alternate = False
        st.session_state.wakka_sound = False
        st.session_state.power_sound = False
        st.session_state.ghost_sound = False
        st.session_state.level_sound = False
        st.session_state.game_over_sound = False
        st.session_state.win_sound = False
        st.session_state.combo_sound = False
        st.session_state.start_sound = True
        st.session_state.last_move_time = time.time()
        st.session_state.maze = None
        st.session_state.player_pos = [1, 1]
        st.session_state.dots = []
        st.session_state.power_pellets = []
        st.session_state.ghosts = []
        st.session_state.move_history = []
        st.session_state.undo_available = False
        st.session_state.current_skin = 'classic'
        st.session_state.unlocked_skins = ['classic', 'meral']
        st.session_state.multiplayer_enabled = False
        st.session_state.daily_challenge = None
        st.session_state.daily_challenge_completed = False
        st.session_state.project_ideas = []
        st.session_state.db_initialized = False
        st.session_state.q_table = {}
        st.session_state.q_learning = {
            'learning_rate': 0.1,
            'discount_factor': 0.9,
            'exploration_rate': 0.2,
            'training_mode': False,
            'episode_count': 0
        }
        load_high_score()

init_session_state()

# ============================================
# VERİTABANI
# ============================================

def init_database():
    if not st.session_state.db_initialized:
        try:
            os.makedirs('data', exist_ok=True)
            conn = sqlite3.connect('data/maze_chase.db')
            c = conn.cursor()
            c.execute('''CREATE TABLE IF NOT EXISTS scores
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          player_name TEXT,
                          score INTEGER,
                          grid_size INTEGER,
                          difficulty TEXT,
                          timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
            conn.commit()
            conn.close()
            st.session_state.db_initialized = True
        except:
            pass

def save_score(player_name, score, grid_size, difficulty):
    try:
        conn = sqlite3.connect('data/maze_chase.db')
        c = conn.cursor()
        c.execute("INSERT INTO scores (player_name, score, grid_size, difficulty) VALUES (?, ?, ?, ?)",
                  (player_name, score, grid_size, difficulty))
        conn.commit()
        conn.close()
        return True
    except:
        return False

def get_leaderboard(limit=10):
    try:
        conn = sqlite3.connect('data/maze_chase.db')
        df = pd.read_sql_query(f"SELECT player_name, score, grid_size, difficulty, timestamp FROM scores ORDER BY score DESC LIMIT {limit}", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()

def save_high_score():
    try:
        os.makedirs('data', exist_ok=True)
        with open('data/high_score.json', 'w') as f:
            json.dump({'score': st.session_state.high_score, 'name': st.session_state.high_score_name}, f)
    except:
        pass

def load_high_score():
    try:
        if os.path.exists('data/high_score.json'):
            with open('data/high_score.json', 'r') as f:
                data = json.load(f)
                st.session_state.high_score = data.get('score', 0)
                st.session_state.high_score_name = data.get('name', '')
    except:
        pass

# ============================================
# LABİRENT OLUŞTURMA
# ============================================

def generate_maze(size):
    maze = np.ones((size, size), dtype=int)
    stack = [(1, 1)]
    maze[1, 1] = 0
    while stack:
        x, y = stack[-1]
        neighbors = []
        for dx, dy in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
            nx, ny = x + dx, y + dy
            if 0 < nx < size and 0 < ny < size and maze[nx, ny] == 1:
                neighbors.append((nx, ny, dx//2, dy//2))
        if neighbors:
            nx, ny, mx, my = random.choice(neighbors)
            maze[x + mx, y + my] = 0
            maze[nx, ny] = 0
            stack.append((nx, ny))
        else:
            stack.pop()
    maze[0, :] = 1
    maze[-1, :] = 1
    maze[:, 0] = 1
    maze[:, -1] = 1
    maze[1, 1] = 0
    maze[size-2, size-2] = 0
    return maze

def get_dots(maze):
    dots = []
    for i in range(1, maze.shape[0]-1):
        for j in range(1, maze.shape[1]-1):
            if maze[i, j] == 0:
                dots.append([i, j])
    return dots

def get_power_pellets(maze, dots):
    if len(dots) < 10:
        return []
    num_pellets = random.randint(1, 2)
    pellets = []
    available = [d for d in dots if abs(d[0]-1) + abs(d[1]-1) > 4]
    for _ in range(min(num_pellets, len(available))):
        if available:
            idx = random.randint(0, len(available)-1)
            pellets.append(available.pop(idx))
    return pellets

def create_meral_maze(size=15):
    """MERAL temalı labirent - sınır güvenli"""
    if size < 15:
        size = 15
    maze = generate_maze(size)
    
    # MERAL yazısı için güvenli sınırlar (index 0'dan size-1'e kadar)
    # Sadece yeterli alan varsa yaz
    try:
        # M harfi (sütun 2-4)
        if size > 5:
            for i in range(2, 5):
                if i < size and 2 < size and 3 < size:
                    maze[i, 2] = 1
                    maze[i, 3] = 1
            if 2 < size and 4 < size:
                maze[2, 4] = 1
            if 4 < size and 4 < size:
                maze[4, 4] = 1
        
        # E harfi (sütun 6-8)
        if size > 9:
            for i in range(2, 5):
                if i < size and 6 < size:
                    maze[i, 6] = 1
            if 2 < size and 7 < size:
                maze[2, 7] = 1
            if 2 < size and 8 < size:
                maze[2, 8] = 1
            if 4 < size and 7 < size:
                maze[4, 7] = 1
            if 4 < size and 8 < size:
                maze[4, 8] = 1
        
        # R harfi (sütun 10-12)
        if size > 13:
            for i in range(2, 5):
                if i < size and 10 < size:
                    maze[i, 10] = 1
            if 2 < size and 11 < size:
                maze[2, 11] = 1
            if 2 < size and 12 < size:
                maze[2, 12] = 1
            if 3 < size and 11 < size:
                maze[3, 11] = 1
            if 4 < size and 10 < size:
                maze[4, 10] = 1
            if 4 < size and 11 < size:
                maze[4, 11] = 1
        
        # A harfi (sütun 14-16) - sadece size >= 17 ise
        if size > 17:
            for i in range(2, 5):
                if i < size and 14 < size:
                    maze[i, 14] = 1
            if 2 < size and 15 < size:
                maze[2, 15] = 1
            if 2 < size and 16 < size:
                maze[2, 16] = 1
            if 3 < size and 15 < size:
                maze[3, 15] = 1
            if 4 < size and 15 < size:
                maze[4, 15] = 1
        
        # L harfi (sütun 18-20) - sadece size >= 21 ise
        if size > 21:
            for i in range(2, 5):
                if i < size and 18 < size:
                    maze[i, 18] = 1
            if 4 < size and 19 < size:
                maze[4, 19] = 1
            if 4 < size and 20 < size:
                maze[4, 20] = 1
    except IndexError:
        pass
    
    return maze

# ============================================
# HAYALET AI
# ============================================

def initialize_ghosts(size):
    corners = [[1, 1], [1, size-2], [size-2, 1], [size-2, size-2]]
    ghost_data = [
        {'name': 'Blinky', 'color': '#FF0000', 'personality': 'aggressive'},
        {'name': 'Pinky', 'color': '#FFB8FF', 'personality': 'chaser'},
        {'name': 'Inky', 'color': '#00FFFF', 'personality': 'ambusher'},
        {'name': 'Clyde', 'color': '#FFB852', 'personality': 'random'}
    ]
    ghosts = []
    for i, pos in enumerate(corners):
        if i < len(ghost_data):
            ghosts.append({
                'pos': pos.copy(),
                'color': ghost_data[i]['color'],
                'name': ghost_data[i]['name'],
                'personality': ghost_data[i]['personality'],
                'frightened': False,
                'direction': 'right',
                'speed': 1.0,
                'scatter_mode': False,
                'spawn_animation': 0,
                'in_house': i > 0,
                'exit_timer': i * 30
            })
    return ghosts

def get_neighbors(pos, maze):
    x, y = pos
    neighbors = []
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < maze.shape[0] and 0 <= ny < maze.shape[1] and maze[nx, ny] == 0:
            neighbors.append([nx, ny])
    return neighbors

def find_shortest_path(start, target, maze):
    neighbors = get_neighbors(start, maze)
    if not neighbors:
        return None
    queue = deque([(start[0], start[1], [])])
    visited = set([(start[0], start[1])])
    while queue:
        x, y, path = queue.popleft()
        if (x, y) == (target[0], target[1]):
            if path:
                return path[0]
            return [x, y]
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < maze.shape[0] and 0 <= ny < maze.shape[1] and maze[nx, ny] == 0 and (nx, ny) not in visited:
                visited.add((nx, ny))
                new_path = path + [[nx, ny]]
                queue.append((nx, ny, new_path))
    return random.choice(neighbors) if neighbors else None

def move_ghosts():
    if st.session_state.paused:
        return
    if st.session_state.power_mode:
        st.session_state.power_timer -= st.session_state.game_speed
        if st.session_state.power_timer <= 0:
            st.session_state.power_mode = False
            for ghost in st.session_state.ghosts:
                ghost['frightened'] = False
    st.session_state.ghost_wave_offset += 0.05
    for ghost in st.session_state.ghosts:
        if ghost.get('spawn_animation', 0) < 100:
            ghost['spawn_animation'] += 3
        if ghost.get('in_house', False):
            ghost['exit_timer'] -= 1
            if ghost['exit_timer'] <= 0:
                ghost['in_house'] = False
                ghost['pos'] = [1, 1]
                if st.session_state.particle_effects:
                    create_particles([1, 1], ghost['color'], 10)
            continue
        pos = ghost['pos']
        maze = st.session_state.maze
        player = st.session_state.player_pos
        neighbors = get_neighbors(pos, maze)
        if not neighbors:
            continue
        if ghost.get('scatter_mode', False):
            corners = [[1, 1], [1, maze.shape[0]-2], [maze.shape[0]-2, 1], [maze.shape[0]-2, maze.shape[0]-2]]
            target = random.choice(corners)
            best = find_shortest_path(pos, target, maze)
            ghost['pos'] = best if best else random.choice(neighbors)
        elif ghost['frightened']:
            distances = [abs(n[0] - player[0]) + abs(n[1] - player[1]) for n in neighbors]
            max_dist = max(distances)
            best = [n for n, d in zip(neighbors, distances) if d == max_dist]
            ghost['pos'] = random.choice(best)
        else:
            difficulty = st.session_state.ai_difficulty
            if difficulty == 'Easy (Random)':
                ghost['pos'] = random.choice(neighbors)
            elif difficulty == 'Medium (Chase Player)':
                distances = [abs(n[0] - player[0]) + abs(n[1] - player[1]) for n in neighbors]
                min_dist = min(distances)
                best = [n for n, d in zip(neighbors, distances) if d == min_dist]
                ghost['pos'] = random.choice(best) if random.random() > 0.2 else random.choice(neighbors)
            else:
                best = find_shortest_path(pos, player, maze)
                ghost['pos'] = best if best else random.choice(neighbors)
        if ghost['pos'][0] > pos[0]:
            ghost['direction'] = 'down'
        elif ghost['pos'][0] < pos[0]:
            ghost['direction'] = 'up'
        elif ghost['pos'][1] > pos[1]:
            ghost['direction'] = 'right'
        elif ghost['pos'][1] < pos[1]:
            ghost['direction'] = 'left'

def check_ghost_collision():
    player = st.session_state.player_pos
    for ghost in st.session_state.ghosts[:]:
        if ghost['pos'] == player:
            if ghost['frightened']:
                st.session_state.ghosts.remove(ghost)
                st.session_state.ghosts_eaten += 1
                total = 200 + (st.session_state.ghosts_eaten * 200)
                st.session_state.score += total
                st.session_state.combo_counter = 0
                st.session_state.ghost_sound = True
                if st.session_state.particle_effects:
                    create_particles(player, '#00FF00', 15)
                add_notification(f"👻 {ghost['name']} yendi! +{total} puan")
                if st.session_state.ghosts_eaten >= 5:
                    st.session_state.achievements['ghost_hunter'] = True
                new_ghost = {
                    'pos': [1, 1],
                    'color': ghost['color'],
                    'name': ghost['name'],
                    'personality': ghost['personality'],
                    'frightened': False,
                    'direction': 'right',
                    'speed': 1.0,
                    'scatter_mode': False,
                    'spawn_animation': 0,
                    'in_house': True,
                    'exit_timer': 30
                }
                st.session_state.ghosts.append(new_ghost)
            else:
                if st.session_state.shield:
                    st.session_state.shield = False
                    add_notification("🛡️ Kalkan kırıldı!")
                    continue
                st.session_state.lives -= 1
                st.session_state.combo_counter = 0
                st.session_state.screen_shake = 10
                st.session_state.pacman_death_animation = True
                st.session_state.pacman_death_timer = 0
                if st.session_state.particle_effects:
                    create_particles(player, '#FF0000', 20)
                if st.session_state.lives <= 0:
                    st.session_state.game_over = True
                    st.session_state.game_over_sound = True
                    if st.session_state.score > st.session_state.high_score:
                        st.session_state.high_score = st.session_state.score
                        st.session_state.high_score_name = st.session_state.player_name
                        save_high_score()
                    add_notification("💀 Oyun Bitti!")
                else:
                    st.session_state.player_pos = [1, 1]
                    st.session_state.ghosts = initialize_ghosts(st.session_state.maze.shape[0])
                    st.session_state.power_mode = False
                    st.session_state.power_timer = 0.0
                    st.session_state.power_pellets = get_power_pellets(st.session_state.maze, st.session_state.dots)
                    add_notification(f"❤️ Can kaybı! {st.session_state.lives} can kaldı.")
                break

def update_scatter_mode():
    if not st.session_state.power_mode:
        st.session_state.ghost_scatter_timer += 1
        if st.session_state.ghost_scatter_timer >= 420:
            st.session_state.ghost_scatter_timer = 0
            st.session_state.ghost_scatter_mode = not st.session_state.ghost_scatter_mode
            for ghost in st.session_state.ghosts:
                ghost['scatter_mode'] = st.session_state.ghost_scatter_mode

# ============================================
# OYUN MEKANİKLERİ
# ============================================

def initialize_game():
    grid_size = st.session_state.grid_size
    if st.session_state.color_palette == 'MERAL Doodle':
        st.session_state.maze = create_meral_maze(grid_size)
    else:
        st.session_state.maze = generate_maze(grid_size)
    st.session_state.player_pos = [1, 1]
    st.session_state.dots = get_dots(st.session_state.maze)
    st.session_state.power_pellets = get_power_pellets(st.session_state.maze, st.session_state.dots)
    st.session_state.ghosts = initialize_ghosts(st.session_state.maze.shape[0])
    st.session_state.score = 0
    st.session_state.lives = 3
    st.session_state.game_over = False
    st.session_state.game_won = False
    st.session_state.paused = False
    st.session_state.power_mode = False
    st.session_state.power_timer = 0.0
    st.session_state.combo_counter = 0
    st.session_state.combo_multiplier = 1
    st.session_state.ghosts_eaten = 0
    st.session_state.move_counter = 0
    st.session_state.total_dots_collected = 0
    st.session_state.shield = False
    st.session_state.magnet = False
    st.session_state.double_points = False
    st.session_state.screen_shake = 0
    st.session_state.level = 1
    st.session_state.level_progress = 0
    st.session_state.fruit_spawned = False
    st.session_state.fruit_position = None
    st.session_state.fruit_type = None
    st.session_state.fruit_timer = 0
    st.session_state.bonus_dot_positions = []
    st.session_state.particles = []
    st.session_state.power_ups = []
    st.session_state.special_items = []
    st.session_state.event_active = False
    st.session_state.event_timer = 0
    st.session_state.special_events = []
    st.session_state.pacman_death_animation = False
    st.session_state.pacman_death_timer = 0
    st.session_state.show_level_up = False
    st.session_state.level_up_timer = 0
    st.session_state.show_score_animation = False
    st.session_state.score_animation_timer = 0
    st.session_state.ghost_scatter_mode = False
    st.session_state.ghost_scatter_timer = 0
    st.session_state.start_animation = True
    st.session_state.start_timer = 0
    st.session_state.start_text = "3"
    st.session_state.last_move_time = time.time()
    st.session_state.game_initialized = True
    st.session_state.move_history = []
    st.session_state.undo_available = False
    st.session_state.start_sound = True
    generate_star_field()
    create_bonus_dots()
    generate_special_items()
    generate_power_ups()

def create_bonus_dots():
    if len(st.session_state.bonus_dot_positions) < 3:
        attempts = 0
        while attempts < 50 and len(st.session_state.bonus_dot_positions) < 3:
            x = random.randint(2, st.session_state.maze.shape[0]-3)
            y = random.randint(2, st.session_state.maze.shape[1]-3)
            if st.session_state.maze[x, y] == 0:
                st.session_state.bonus_dot_positions.append([x, y])
            attempts += 1

def generate_special_items():
    special_types = ['⭐', '💎', '🍓', '🌟', '🎯', '👑', '🎪']
    for _ in range(random.randint(2, 4)):
        attempts = 0
        while attempts < 50:
            x = random.randint(2, st.session_state.maze.shape[0]-3)
            y = random.randint(2, st.session_state.maze.shape[1]-3)
            if st.session_state.maze[x, y] == 0:
                st.session_state.special_items.append({
                    'pos': [x, y],
                    'type': random.choice(special_types),
                    'value': random.randint(50, 150),
                    'collected': False,
                    'effect': random.choice(['bonus', 'speed', 'shield', 'extra_life', 'magnet', 'ghost_bomb'])
                })
                break
            attempts += 1

def generate_power_ups():
    power_types = ['⚡', '🛡️', '🚀', '💫', '🔥', '❄️']
    for _ in range(random.randint(1, 3)):
        attempts = 0
        while attempts < 50:
            x = random.randint(2, st.session_state.maze.shape[0]-3)
            y = random.randint(2, st.session_state.maze.shape[1]-3)
            if st.session_state.maze[x, y] == 0:
                st.session_state.power_ups.append({
                    'pos': [x, y],
                    'type': random.choice(power_types),
                    'active': False,
                    'duration': 0,
                    'effect': random.choice(['speed_boost', 'shield', 'ghost_freeze', 'magnet', 'fire', 'ice'])
                })
                break
            attempts += 1

def generate_star_field():
    st.session_state.star_field = []
    for _ in range(150):
        st.session_state.star_field.append({
            'x': random.randint(0, 100),
            'y': random.randint(0, 100),
            'size': random.uniform(1, 3),
            'speed': random.uniform(0.5, 2),
            'opacity': random.uniform(0.2, 0.8)
        })

def activate_special_event():
    if not st.session_state.event_active and random.random() < 0.02:
        events = [
            {'type': 'double_points', 'duration': 30, 'message': '🌟 ÇİFT PUAN!', 'color': '#FFD700'},
            {'type': 'speed_boost', 'duration': 20, 'message': '⚡ HIZ ARTIŞI!', 'color': '#00FF00'},
            {'type': 'ghost_freeze', 'duration': 15, 'message': '❄️ HAYALETLER DONDU!', 'color': '#00BFFF'},
            {'type': 'magnet', 'duration': 25, 'message': '🧲 MIKNATIS AKTİF!', 'color': '#FF6B6B'}
        ]
        event = random.choice(events)
        st.session_state.event_active = True
        st.session_state.event_timer = event['duration']
        st.session_state.special_events.append(event)
        if event['type'] == 'double_points':
            st.session_state.double_points = True
        add_notification(f"🎉 {event['message']}")
        create_particles(st.session_state.player_pos, event['color'], 30)

def update_special_events():
    if st.session_state.event_active:
        st.session_state.event_timer -= 1
        if st.session_state.event_timer <= 0:
            st.session_state.event_active = False
            st.session_state.double_points = False
            st.session_state.special_events = []
            add_notification("⏰ Etkinlik sona erdi!")

def move_player(direction):
    if st.session_state.game_over or st.session_state.game_won or st.session_state.paused:
        return
    if direction in ['w', 'up']:
        st.session_state.pacman_direction = 'up'
    elif direction in ['s', 'down']:
        st.session_state.pacman_direction = 'down'
    elif direction in ['a', 'left']:
        st.session_state.pacman_direction = 'left'
    elif direction in ['d', 'right']:
        st.session_state.pacman_direction = 'right'
    st.session_state.pacman_mouth_timer += 1
    if st.session_state.pacman_mouth_timer % 4 == 0:
        st.session_state.pacman_mouth_open = not st.session_state.pacman_mouth_open
    player = st.session_state.player_pos
    new_pos = player.copy()
    if direction == 'w' or direction == 'up':
        new_pos[0] -= 1
    elif direction == 's' or direction == 'down':
        new_pos[0] += 1
    elif direction == 'a' or direction == 'left':
        new_pos[1] -= 1
    elif direction == 'd' or direction == 'right':
        new_pos[1] += 1
    maze = st.session_state.maze
    if new_pos[0] < 0:
        new_pos[0] = maze.shape[0] - 1
    elif new_pos[0] >= maze.shape[0]:
        new_pos[0] = 0
    if new_pos[1] < 0:
        new_pos[1] = maze.shape[1] - 1
    elif new_pos[1] >= maze.shape[1]:
        new_pos[1] = 0
    if maze[new_pos[0], new_pos[1]] == 0:
        st.session_state.move_history.append({'from': player.copy(), 'to': new_pos.copy(), 'timestamp': time.time()})
        if len(st.session_state.move_history) > 100:
            st.session_state.move_history = st.session_state.move_history[-100:]
        st.session_state.undo_available = True
        st.session_state.player_pos = new_pos
        st.session_state.move_counter += 1
        st.session_state.last_move_time = time.time()
        collect_dot(new_pos)
        check_power_pellet(new_pos)
        check_bonus_dot(new_pos)
        check_fruit(new_pos)
        check_special_item(new_pos)
        check_power_up(new_pos)
        move_ghosts()
        check_ghost_collision()
        update_combo()
        update_level()
        spawn_fruit()
        update_fruit_timer()
        activate_special_event()
        update_special_events()
        update_scatter_mode()

def collect_dot(pos):
    for dot in st.session_state.dots[:]:
        if dot == pos:
            st.session_state.dots.remove(dot)
            base_score = 10
            if st.session_state.double_points:
                base_score *= 2
            combo_bonus = min(st.session_state.combo_counter // 5, 10) * 5
            total = base_score + combo_bonus
            st.session_state.score += total
            st.session_state.combo_counter += 1
            st.session_state.total_dots_collected += 1
            st.session_state.level_progress += 1
            st.session_state.show_score_animation = True
            st.session_state.score_animation_text = f"+{total}"
            st.session_state.score_animation_timer = 0
            st.session_state.wakka_sound = True
            if st.session_state.particle_effects:
                create_particles(pos, '#FFD700', 5)
            if not st.session_state.achievements['first_dot']:
                st.session_state.achievements['first_dot'] = True
                add_notification("🎯 İlk noktayı topladın!")
            if st.session_state.combo_counter >= 10:
                st.session_state.achievements['speed_demon'] = True
                if st.session_state.combo_counter % 10 == 0:
                    add_notification(f"🔥 {st.session_state.combo_counter} komboda! x{st.session_state.combo_multiplier} çarpan!")
                    st.session_state.combo_sound = True
            break

def check_power_pellet(pos):
    for pellet in st.session_state.power_pellets[:]:
        if pellet == pos:
            st.session_state.power_pellets.remove(pellet)
            st.session_state.power_mode = True
            st.session_state.power_timer = 8.0
            st.session_state.score += 50
            st.session_state.combo_counter = 0
            st.session_state.power_sound = True
            for ghost in st.session_state.ghosts:
                ghost['frightened'] = True
            if st.session_state.particle_effects:
                create_particles(pos, '#FF00FF', 20)
            add_notification("⚡ Power Pellet yendi!")
            st.session_state.show_score_animation = True
            st.session_state.score_animation_text = "+50 ⚡"
            st.session_state.score_animation_timer = 0
            break

def check_bonus_dot(pos):
    if pos in st.session_state.bonus_dot_positions:
        st.session_state.bonus_dot_positions.remove(pos)
        st.session_state.score += 50
        st.session_state.show_score_animation = True
        st.session_state.score_animation_text = "+50 ⭐"
        st.session_state.score_animation_timer = 0
        if st.session_state.particle_effects:
            create_particles(pos, '#00FF00', 10)
        add_notification("⭐ Bonus nokta! +50 puan")

def check_fruit(pos):
    if st.session_state.fruit_spawned and st.session_state.fruit_position == pos:
        st.session_state.score += st.session_state.fruit_value
        st.session_state.fruit_spawned = False
        st.session_state.fruit_position = None
        st.session_state.show_score_animation = True
        st.session_state.score_animation_text = f"+{st.session_state.fruit_value} 🍎"
        st.session_state.score_animation_timer = 0
        if st.session_state.particle_effects:
            create_particles(pos, '#FFD700', 15)
        add_notification(f"🍎 Meyve toplandı! +{st.session_state.fruit_value} puan")

def check_special_item(pos):
    for item in st.session_state.special_items[:]:
        if item['pos'] == pos and not item['collected']:
            item['collected'] = True
            st.session_state.score += item['value']
            if item['effect'] == 'bonus':
                st.session_state.score += 50
                add_notification(f"🎉 Bonus! +{item['value']} puan")
                st.session_state.show_score_animation = True
                st.session_state.score_animation_text = f"+{item['value']} ⭐"
                create_particles(pos, '#FFD700', 15)
            elif item['effect'] == 'speed':
                st.session_state.game_speed = max(0.1, st.session_state.game_speed * 0.8)
                add_notification("🚀 Hız arttı!")
                create_particles(pos, '#00BFFF', 10)
            elif item['effect'] == 'shield':
                st.session_state.shield = True
                add_notification("🛡️ Kalkan aktif!")
                create_particles(pos, '#00FF00', 15)
            elif item['effect'] == 'extra_life':
                st.session_state.lives += 1
                add_notification("❤️ Extra can kazandın!")
                create_particles(pos, '#FF0000', 10)
            elif item['effect'] == 'magnet':
                st.session_state.magnet = True
                collect_nearby_dots(pos)
                add_notification("🧲 Mıknatıs aktif!")
                create_particles(pos, '#FF6B6B', 20)
            elif item['effect'] == 'ghost_bomb':
                for ghost in st.session_state.ghosts[:]:
                    st.session_state.ghosts.remove(ghost)
                    st.session_state.ghosts_eaten += 1
                    st.session_state.score += 300
                add_notification("💣 Tüm hayaletler yok edildi!")
                create_particles(pos, '#FF0000', 30)
            st.session_state.dot_sound = True
            break

def check_power_up(pos):
    for power_up in st.session_state.power_ups[:]:
        if power_up['pos'] == pos and not power_up['active']:
            power_up['active'] = True
            power_up['duration'] = 30
            if power_up['effect'] == 'speed_boost':
                st.session_state.combo_multiplier = 2
                add_notification("⚡ Hız bonusu aktif! x2 çarpan")
                create_particles(pos, '#00FF00', 20)
            elif power_up['effect'] == 'shield':
                st.session_state.shield = True
                add_notification("🛡️ Kalkan aktif!")
                create_particles(pos, '#00BFFF', 15)
            elif power_up['effect'] == 'ghost_freeze':
                for ghost in st.session_state.ghosts:
                    ghost['frightened'] = True
                add_notification("❄️ Hayaletler dondu!")
                create_particles(pos, '#00BFFF', 20)
            elif power_up['effect'] == 'magnet':
                st.session_state.magnet = True
                collect_nearby_dots(pos)
                add_notification("🧲 Mıknatıs aktif!")
                create_particles(pos, '#FF6B6B', 15)
            elif power_up['effect'] == 'fire':
                add_notification("🔥 Ateş gücü! Hayaletler kaçıyor!")
                for ghost in st.session_state.ghosts:
                    ghost['frightened'] = True
                    ghost['speed'] = 1.5
                create_particles(pos, '#FF4500', 25)
            elif power_up['effect'] == 'ice':
                add_notification("❄️ Buz gücü! Her şey yavaşladı!")
                st.session_state.game_speed = min(1.0, st.session_state.game_speed * 1.5)
                create_particles(pos, '#00BFFF', 20)
            st.session_state.show_score_animation = True
            st.session_state.score_animation_text = "💫 POWER-UP"
            st.session_state.score_animation_timer = 0
            break

def collect_nearby_dots(pos, radius=3):
    count = 0
    for dot in st.session_state.dots[:]:
        if abs(dot[0] - pos[0]) <= radius and abs(dot[1] - pos[1]) <= radius:
            st.session_state.dots.remove(dot)
            st.session_state.score += 10
            st.session_state.combo_counter += 1
            count += 1
            if st.session_state.particle_effects:
                create_particles(dot, '#00BFFF', 5)
    if count > 0:
        add_notification(f"🧲 {count} nokta mıknatısla toplandı!")

def spawn_fruit():
    if not st.session_state.fruit_spawned and st.session_state.total_dots_collected % 50 == 0 and st.session_state.total_dots_collected > 0:
        fruits = [('🍒', 100), ('🍓', 200), ('🍊', 300), ('🍎', 400), ('🍇', 500)]
        fruit_type, fruit_value = random.choice(fruits)
        attempts = 0
        while attempts < 50:
            x = random.randint(2, st.session_state.maze.shape[0]-3)
            y = random.randint(2, st.session_state.maze.shape[1]-3)
            if st.session_state.maze[x, y] == 0:
                st.session_state.fruit_position = [x, y]
                st.session_state.fruit_type = fruit_type
                st.session_state.fruit_value = fruit_value
                st.session_state.fruit_spawned = True
                st.session_state.fruit_timer = 100
                add_notification(f"🍎 {fruit_type} meyvesi çıktı! +{fruit_value} puan")
                break
            attempts += 1

def update_fruit_timer():
    if st.session_state.fruit_spawned:
        st.session_state.fruit_timer -= 1
        if st.session_state.fruit_timer <= 0:
            st.session_state.fruit_spawned = False
            st.session_state.fruit_position = None
            add_notification("⏰ Meyve kayboldu!")

def update_combo():
    if st.session_state.combo_counter >= 20:
        st.session_state.combo_multiplier = 3
    elif st.session_state.combo_counter >= 10:
        st.session_state.combo_multiplier = 2
    else:
        st.session_state.combo_multiplier = 1

def update_level():
    required = 50 + (st.session_state.level - 1) * 25
    if st.session_state.level_progress >= required:
        st.session_state.level += 1
        st.session_state.level_progress = 0
        st.session_state.score += st.session_state.level * 50
        st.session_state.show_level_up = True
        st.session_state.level_up_timer = 0
        st.session_state.level_sound = True
        add_notification(f"🎉 Seviye {st.session_state.level}!")
        if st.session_state.level >= 10:
            st.session_state.achievements['level_master'] = True
        if st.session_state.level % 3 == 0:
            new_size = min(18, st.session_state.grid_size + 1)
            if new_size != st.session_state.grid_size:
                st.session_state.grid_size = new_size
                st.session_state.maze = generate_maze(new_size)
                st.session_state.dots = get_dots(st.session_state.maze)
                st.session_state.power_pellets = get_power_pellets(st.session_state.maze, st.session_state.dots)
                st.session_state.player_pos = [1, 1]
                add_notification(f"🏗️ Labirent büyüdü! {new_size}x{new_size}")

# ============================================
# SES EFEKTLERİ
# ============================================

def generate_wakka_sound():
    try:
        sample_rate = 22050
        duration = 0.06
        t = np.linspace(0, duration, int(sample_rate * duration))
        freq = 440 if not st.session_state.wakka_alternate else 330
        st.session_state.wakka_alternate = not st.session_state.wakka_alternate
        wave = np.sin(2 * np.pi * freq * t) * np.exp(-t * 12)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_power_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.3, int(sample_rate * 0.3))
        wave = np.sin(2 * np.pi * 880 * t) * np.exp(-t * 3)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_ghost_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.2, int(sample_rate * 0.2))
        wave = np.sin(2 * np.pi * 330 * t) * np.exp(-t * 4)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_level_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.4, int(sample_rate * 0.4))
        wave = np.sin(2 * np.pi * 660 * t) * np.exp(-t * 2)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_game_over_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.5, int(sample_rate * 0.5))
        wave = np.sin(2 * np.pi * 200 * t) * np.exp(-t * 5)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_win_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.5, int(sample_rate * 0.5))
        wave = np.sin(2 * np.pi * 523 * t) * np.exp(-t * 2)
        wave += np.sin(2 * np.pi * 659 * t) * np.exp(-t * 2)
        wave += np.sin(2 * np.pi * 784 * t) * np.exp(-t * 2)
        wave = (wave / 3 * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_combo_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.15, int(sample_rate * 0.15))
        wave = np.sin(2 * np.pi * 880 * t) * np.exp(-t * 6)
        wave += np.sin(2 * np.pi * 1100 * t) * np.exp(-t * 6)
        wave = (wave / 2 * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

def generate_start_sound():
    try:
        sample_rate = 22050
        t = np.linspace(0, 0.4, int(sample_rate * 0.4))
        freq = 880 - 440 * t / 0.4
        wave = np.sin(2 * np.pi * freq * t) * np.exp(-t * 3)
        wave = (wave * 32767).astype(np.int16) * st.session_state.sfx_volume
        return wave.tobytes()
    except:
        return b''

# ============================================
# GÖRSELLEŞTİRME
# ============================================

def create_particles(pos, color, count=15):
    for _ in range(count):
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(1, 3)
        st.session_state.particles.append({
            'x': pos[0],
            'y': pos[1],
            'dx': math.cos(angle) * speed * 0.1,
            'dy': math.sin(angle) * speed * 0.1 - 0.02,
            'life': random.uniform(0.5, 1.2),
            'color': color,
            'size': random.uniform(2, 5)
        })

def update_particles():
    for p in st.session_state.particles[:]:
        p['x'] += p['dx']
        p['y'] += p['dy']
        p['dx'] *= 0.99
        p['dy'] += 0.01
        p['life'] -= 0.02
        if p['life'] <= 0:
            st.session_state.particles.remove(p)

def add_notification(msg):
    st.session_state.notifications.append({'message': msg, 'timestamp': time.time()})
    if len(st.session_state.notifications) > 50:
        st.session_state.notifications = st.session_state.notifications[-50:]

def create_maze_html():
    if st.session_state.maze is None:
        return "<div style='color:white;text-align:center;padding:50px;'>Labirent yükleniyor...</div>"
    maze = st.session_state.maze
    player = st.session_state.player_pos
    dots = st.session_state.dots
    ghosts = st.session_state.ghosts
    power_pellets = st.session_state.power_pellets
    bonus_dots = st.session_state.bonus_dot_positions
    fruit_pos = st.session_state.fruit_position
    fruit_type = st.session_state.fruit_type
    special_items = st.session_state.special_items
    power_ups = st.session_state.power_ups
    grid_size = maze.shape[0]
    cell_size = max(25, min(40, (800 - 40) // grid_size))
    camera_angle = st.session_state.camera_angle
    weather = st.session_state.weather_effect
    weather_style = ""
    if weather == 'rain':
        weather_style = "background-image: radial-gradient(circle, rgba(255,255,255,0.05) 1px, transparent 1px); background-size: 20px 20px;"
    elif weather == 'fog':
        weather_style = "filter: blur(1px);"
    elif weather == 'night':
        weather_style = "background-color: #000022; box-shadow: inset 0 0 50px rgba(0,0,255,0.2);"
    transform = f"rotateX({camera_angle}deg)"
    html = f'''
    <style>
        .maze-grid {{
            display: grid;
            grid-template-columns: repeat({grid_size}, {cell_size}px);
            gap: 2px;
            justify-content: center;
            padding: 15px;
            border-radius: 15px;
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            box-shadow: 0 0 30px rgba(0,0,0,0.5);
            transform: {transform};
            transition: transform 0.5s ease;
            perspective: 800px;
            {weather_style}
        }}
        .maze-cell {{
            width: {cell_size}px;
            height: {cell_size}px;
            border-radius: 4px;
            position: relative;
            transition: transform 0.3s ease;
        }}
        .maze-cell:hover {{
            transform: translateZ(5px);
        }}
        .player-glow {{
            animation: pulse 0.5s ease-in-out infinite alternate;
        }}
        @keyframes pulse {{
            from {{ box-shadow: 0 0 10px #FFD700, 0 0 20px #FFD700; }}
            to {{ box-shadow: 0 0 20px #FFD700, 0 0 40px #FFD700, 0 0 60px #FFD700; }}
        }}
        .ghost-float {{
            animation: float 1s ease-in-out infinite alternate;
        }}
        @keyframes float {{
            from {{ transform: translateY(0px); }}
            to {{ transform: translateY(-3px); }}
        }}
        .power-pulse {{
            animation: powerPulse 0.8s ease-in-out infinite alternate;
        }}
        @keyframes powerPulse {{
            from {{ box-shadow: 0 0 10px #FF0000; transform: scale(0.9); }}
            to {{ box-shadow: 0 0 30px #FF0000; transform: scale(1.1); }}
        }}
        .dot-twinkle {{
            animation: twinkle 0.5s ease-in-out infinite alternate;
        }}
        @keyframes twinkle {{
            from {{ opacity: 0.5; transform: scale(0.8); }}
            to {{ opacity: 1; transform: scale(1.2); }}
        }}
        .bonus-pulse {{
            animation: bonusPulse 0.5s ease-in-out infinite alternate;
        }}
        @keyframes bonusPulse {{
            from {{ box-shadow: 0 0 10px #00FF00; transform: scale(0.8); }}
            to {{ box-shadow: 0 0 30px #00FF00; transform: scale(1.2); }}
        }}
        .fruit-float {{
            animation: fruitFloat 2s ease-in-out infinite;
        }}
        @keyframes fruitFloat {{
            0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
            50% {{ transform: translateY(-8px) rotate(180deg); }}
        }}
        .special-float {{
            animation: specialFloat 2s ease-in-out infinite;
        }}
        @keyframes specialFloat {{
            0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
            50% {{ transform: translateY(-5px) rotate(180deg); }}
        }}
        .powerup-pulse {{
            animation: powerupPulse 1s ease-in-out infinite alternate;
        }}
        @keyframes powerupPulse {{
            from {{ transform: scale(0.9); opacity: 0.7; }}
            to {{ transform: scale(1.1); opacity: 1; }}
        }}
        .wall {{
            background: linear-gradient(145deg, #2a2a4a, #1a1a3a) !important;
            box-shadow: inset 0 0 10px rgba(0,0,0,0.5);
        }}
        .path {{
            background: #1a1a2a !important;
        }}
        .ghost-spawn {{
            animation: spawnAppear 0.5s ease-out;
        }}
        @keyframes spawnAppear {{
            0% {{ transform: scale(0) rotate(180deg); opacity: 0; }}
            100% {{ transform: scale(1) rotate(0deg); opacity: 1; }}
        }}
    </style>
    <div class="maze-grid">
    '''
    for i in range(grid_size):
        for j in range(grid_size):
            is_wall = maze[i, j] == 1
            is_player = [i, j] == player
            is_dot = [i, j] in dots
            is_power = [i, j] in power_pellets
            is_ghost = any(g['pos'] == [i, j] for g in ghosts)
            is_bonus = [i, j] in bonus_dots
            is_fruit = fruit_pos is not None and [i, j] == fruit_pos
            is_special = any(item['pos'] == [i, j] and not item['collected'] for item in special_items)
            is_power_up = any(pu['pos'] == [i, j] and not pu['active'] for pu in power_ups)
            cell_class = "wall" if is_wall else "path"
            content = ""
            if is_player:
                skin_color = '#FFD700'
                if st.session_state.current_skin == 'gold':
                    skin_color = '#FFD700'
                elif st.session_state.current_skin == 'neon':
                    skin_color = '#00FF00'
                elif st.session_state.current_skin == 'retro':
                    skin_color = '#FF6B00'
                elif st.session_state.current_skin == 'meral':
                    skin_color = '#FF6B6B'
                content = f'''
                <div class="player-glow" style="width:100%;height:100%;border-radius:50%;background:radial-gradient(circle at 30% 30%, #FFFFFF, {skin_color});box-shadow:0 0 20px {skin_color},0 0 40px {skin_color};">
                    <span style="position:absolute;top:-5px;left:50%;transform:translateX(-50%);font-size:8px;color:#FFD700;">{'>>' if st.session_state.pacman_direction == 'right' else '<<' if st.session_state.pacman_direction == 'left' else '^^' if st.session_state.pacman_direction == 'up' else 'vv'}</span>
                </div>
                '''
                if st.session_state.combo_counter >= 5:
                    content += f'<div style="position:absolute;top:-15px;left:50%;transform:translateX(-50%);color:#FFD700;font-size:10px;font-weight:bold;text-shadow:0 0 10px #FFD700;">x{st.session_state.combo_multiplier} 💫</div>'
                if st.session_state.shield:
                    content += '<div style="position:absolute;top:-5px;right:-5px;font-size:12px;">🛡️</div>'
            elif is_ghost:
                ghost = next(g for g in ghosts if g['pos'] == [i, j])
                color = '#00BFFF' if ghost['frightened'] else ghost['color']
                spawn_class = "ghost-spawn" if ghost.get('spawn_animation', 0) < 100 else ""
                content = f'''
                <div class="ghost-float {spawn_class}" style="width:100%;height:100%;border-radius:50%;background:radial-gradient(circle at 30% 30%, #FFFFFF, {color});box-shadow:0 0 15px {color},0 0 30px {color};">
                    <span style="position:absolute;top:2px;left:4px;font-size:8px;opacity:0.6;">{ghost['name'][0]}</span>
                    <span style="position:absolute;bottom:2px;right:4px;font-size:8px;opacity:0.5;">{ghost.get('direction', '➡️')}</span>
                    {f'<span style="position:absolute;top:-8px;right:-8px;font-size:10px;">❄️</span>' if ghost['frightened'] else ''}
                    {f'<span style="position:absolute;top:-8px;left:-8px;font-size:10px;">🌊</span>' if ghost.get('scatter_mode', False) else ''}
                </div>
                '''
            elif is_power:
                content = f'''
                <div class="power-pulse" style="width:80%;height:80%;border-radius:50%;background:radial-gradient(circle at 30% 30%, #FFFFFF, #FF0000);margin:10%;box-shadow:0 0 20px #FF0000;">
                    <span style="position:absolute;bottom:-15px;left:50%;transform:translateX(-50%);font-size:8px;color:#FFD700;">⚡</span>
                </div>
                '''
            elif is_bonus:
                content = f'''
                <div class="bonus-pulse" style="width:40%;height:40%;border-radius:50%;background:radial-gradient(circle at 30% 30%, #FFFFFF, #00FF00);margin:30%;box-shadow:0 0 20px #00FF00;"></div>
                '''
            elif is_fruit:
                content = f'''
                <div class="fruit-float" style="font-size:{cell_size*0.7}px;text-align:center;line-height:{cell_size}px;text-shadow:0 0 20px #FFD700;">{fruit_type}</div>
                '''
            elif is_special:
                item = next(it for it in special_items if it['pos'] == [i, j] and not it['collected'])
                content = f'''
                <div class="special-float" style="font-size:{cell_size*0.7}px;text-align:center;line-height:{cell_size}px;text-shadow:0 0 20px #FFD700;">{item['type']}</div>
                '''
            elif is_power_up:
                pu = next(pu for pu in power_ups if pu['pos'] == [i, j] and not pu['active'])
                content = f'''
                <div class="powerup-pulse" style="font-size:{cell_size*0.7}px;text-align:center;line-height:{cell_size}px;text-shadow:0 0 20px #00FF00;">{pu['type']}</div>
                '''
            elif is_dot:
                content = f'''
                <div class="dot-twinkle" style="width:30%;height:30%;border-radius:50%;background:radial-gradient(circle at 30% 30%, #FFFFFF, #FFD700);margin:35%;"></div>
                '''
            html += f'<div class="maze-cell {cell_class}" style="display:flex;align-items:center;justify-content:center;position:relative;">{content}</div>'
    html += '</div>'
    return html

def render_game_state():
    if st.session_state.screen_shake > 0:
        st.markdown(f"""
        <style>
            .main {{
                animation: shake {st.session_state.screen_shake * 0.01}s ease-out;
            }}
            @keyframes shake {{
                0%, 100% {{ transform: translateX(0); }}
                25% {{ transform: translateX(-{st.session_state.screen_shake}px); }}
                75% {{ transform: translateX({st.session_state.screen_shake}px); }}
            }}
        </style>
        """, unsafe_allow_html=True)
        st.session_state.screen_shake = max(0, st.session_state.screen_shake - 1)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("⭐ Skor", st.session_state.score)
    with col2:
        st.metric("❤️ Can", "🐭" * st.session_state.lives if st.session_state.lives > 0 else "💀")
    with col3:
        st.metric("🎯 Nokta", f"{len(st.session_state.dots)}")
    with col4:
        if st.session_state.power_mode and st.session_state.power_timer > 0:
            st.metric("⚡ Power", f"{st.session_state.power_timer:.1f}s")
            power_pct = st.session_state.power_timer / 8.0 * 100
            color = "#00FF00" if power_pct > 50 else "#FFA500" if power_pct > 25 else "#FF0000"
            st.markdown(f"""
            <div style="width:100%;height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;">
                <div style="width:{power_pct}%;height:100%;background:{color};border-radius:3px;transition:width 0.1s ease;box-shadow:0 0 10px {color};"></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.metric("⚡ Power", "❌")
    with col5:
        st.metric("📊 Seviye", f"{st.session_state.level} {'⭐' * min(st.session_state.level, 5)}")
    required = 50 + (st.session_state.level - 1) * 25
    progress = min(1.0, st.session_state.level_progress / required) if required > 0 else 0
    st.progress(progress, text=f"Seviye {st.session_state.level} - %{int(progress*100)}")
    if st.session_state.fruit_spawned:
        st.info(f"🍎 Meyve çıktı! +{st.session_state.fruit_value} puan - Hemen topla!")
    if st.session_state.event_active:
        for event in st.session_state.special_events:
            st.info(f"🎉 {event['message']} ({st.session_state.event_timer}s kaldı)")

def create_meral_doodle_html():
    return f"""
    <div style="background:linear-gradient(135deg,#667eea 0%,#764ba2 50%,#f093fb 100%);border-radius:30px;padding:50px 30px;margin:10px 0;text-align:center;color:white;box-shadow:0 20px 60px rgba(0,0,0,0.4);position:relative;overflow:hidden;min-height:600px;">
        <div style="position:absolute;top:0;left:0;width:100%;height:100%;overflow:hidden;pointer-events:none;">
            <div class="doodle-particle" style="left:10%;width:20px;height:20px;animation-delay:0s;"></div>
            <div class="doodle-particle" style="left:25%;width:30px;height:30px;animation-delay:2s;"></div>
            <div class="doodle-particle" style="left:40%;width:15px;height:15px;animation-delay:4s;"></div>
            <div class="doodle-particle" style="left:55%;width:25px;height:25px;animation-delay:1s;"></div>
            <div class="doodle-particle" style="left:70%;width:20px;height:20px;animation-delay:3s;"></div>
            <div class="doodle-particle" style="left:85%;width:30px;height:30px;animation-delay:5s;"></div>
        </div>
        <div style="font-size:6em;animation:robot3d 4s ease-in-out infinite;display:inline-block;position:relative;z-index:1;">🤖</div>
        <div style="font-size:4em;animation:pacmanMove 2s ease-in-out infinite;display:inline-block;position:relative;z-index:1;margin:0 20px;">🐭</div>
        <div style="display:flex;justify-content:center;gap:20px;margin:20px 0;position:relative;z-index:1;">
            <span style="font-size:3em;animation:ghostFloat 1.5s ease-in-out infinite;display:inline-block;">👻</span>
            <span style="font-size:3em;animation:ghostFloat 1.5s ease-in-out infinite 0.3s;display:inline-block;">👾</span>
            <span style="font-size:3em;animation:ghostFloat 1.5s ease-in-out infinite 0.6s;display:inline-block;">👻</span>
            <span style="font-size:3em;animation:ghostFloat 1.5s ease-in-out infinite 0.9s;display:inline-block;">👾</span>
        </div>
        <div style="display:flex;justify-content:center;gap:10px;margin:15px 0;position:relative;z-index:1;">
            <div class="doodle-dot"></div>
            <div class="doodle-dot" style="animation-delay:0.2s;"></div>
            <div class="doodle-dot" style="animation-delay:0.4s;"></div>
            <div class="doodle-dot" style="animation-delay:0.6s;"></div>
            <div class="doodle-dot" style="animation-delay:0.8s;"></div>
            <div class="doodle-dot" style="animation-delay:1.0s;"></div>
        </div>
        <h1 style="font-size:5em;font-family:'Arial Black',sans-serif;text-shadow:0 0 30px rgba(255,255,255,0.3);position:relative;z-index:1;margin:20px 0;">
            <span style="color:#FFD700;animation:letterFloat 3s infinite;display:inline-block;">M</span>
            <span style="color:#FF6B6B;animation:letterFloat 3s infinite 0.3s;display:inline-block;">E</span>
            <span style="color:#4ECDC4;animation:letterFloat 3s infinite 0.6s;display:inline-block;">R</span>
            <span style="color:#45B7D1;animation:letterFloat 3s infinite 0.9s;display:inline-block;">A</span>
            <span style="color:#FFA07A;animation:letterFloat 3s infinite 1.2s;display:inline-block;">L</span>
        </h1>
        <p style="font-size:1.5em;opacity:0.95;position:relative;z-index:1;animation:subtitleGlow 2s ease-in-out infinite alternate;margin:10px 0;">MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ</p>
        <p style="font-size:1.2em;opacity:0.8;position:relative;z-index:1;">"Hayal Et, Kodla, Üret!"</p>
        <div style="margin:20px 0;position:relative;z-index:1;">
            <span style="background:rgba(255,255,255,0.15);padding:8px 20px;border-radius:20px;margin:0 5px;display:inline-block;">⬆️ W</span>
            <span style="background:rgba(255,255,255,0.15);padding:8px 20px;border-radius:20px;margin:0 5px;display:inline-block;">⬅️ A</span>
            <span style="background:rgba(255,255,255,0.15);padding:8px 20px;border-radius:20px;margin:0 5px;display:inline-block;">⬇️ S</span>
            <span style="background:rgba(255,255,255,0.15);padding:8px 20px;border-radius:20px;margin:0 5px;display:inline-block;">➡️ D</span>
        </div>
        <button onclick="document.getElementById('doodle_start').click();" style="background:rgba(255,255,255,0.15);backdrop-filter:blur(10px);border:2px solid rgba(255,255,255,0.3);color:white;padding:18px 50px;border-radius:50px;font-size:1.4em;font-weight:bold;cursor:pointer;transition:all 0.3s ease;margin:10px 0;box-shadow:0 5px 20px rgba(0,0,0,0.2);font-family:'Arial Black',sans-serif;position:relative;z-index:1;">🚀 OYNA</button>
        <p style="margin-top:20px;opacity:0.7;font-size:0.9em;position:relative;z-index:1;">MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ © 2024</p>
    </div>
    <style>
        @keyframes robot3d{{0%,100%{{transform:rotateY(0deg) scale(1);}}50%{{transform:rotateY(180deg) scale(1.2);}}}}
        @keyframes pacmanMove{{0%,100%{{transform:translateX(-30px) scale(1);}}50%{{transform:translateX(30px) scale(1.2);}}}}
        @keyframes ghostFloat{{0%,100%{{transform:translateY(0px);}}50%{{transform:translateY(-15px) scale(1.1);}}}}
        @keyframes letterFloat{{0%,100%{{transform:translateY(0) rotate(0deg);}}50%{{transform:translateY(-20px) rotate(10deg);}}}}
        @keyframes subtitleGlow{{from{{text-shadow:0 0 20px rgba(255,255,255,0.2);}}to{{text-shadow:0 0 40px rgba(255,255,255,0.5);}}}}
        .doodle-particle{{position:absolute;background:rgba(255,255,255,0.08);border-radius:50%;animation:particleFloat 12s infinite linear;}}
        @keyframes particleFloat{{0%{{transform:translateY(100vh) rotate(0deg);opacity:0;}}10%{{opacity:1;}}90%{{opacity:1;}}100%{{transform:translateY(-100vh) rotate(720deg);opacity:0;}}}}
        .doodle-dot{{width:12px;height:12px;border-radius:50%;background:#FFD700;animation:dotBlink 1s ease-in-out infinite;box-shadow:0 0 20px rgba(255,215,0,0.3);}}
        @keyframes dotBlink{{0%,100%{{opacity:1;transform:scale(1);}}50%{{opacity:0.3;transform:scale(0.6);}}}}
    </style>
    """

# ============================================
# TUTORIAL VE MENÜLER
# ============================================

def show_tutorial():
    if st.session_state.show_tutorial:
        with st.expander("🎮 OYUN REHBERİ", expanded=True):
            st.markdown("""
            <div style="background: linear-gradient(135deg, #1a1a2e, #16213e); padding:20px; border-radius:15px; color:white; border:2px solid #667eea;">
                <h3 style="color:#FFD700;">🐭 Maze Chase Game - Nasıl Oynanır?</h3>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:20px; margin:15px 0;">
                    <div style="background:rgba(255,255,255,0.05); padding:15px; border-radius:10px;">
                        <h4 style="color:#4ECDC4;">🎯 AMAÇ</h4>
                        <ul style="list-style:none; padding:0;">
                            <li>⭐ Tüm noktaları topla</li>
                            <li>👻 Hayaletlerden kaç</li>
                            <li>⚡ Power pellet ile hayaletleri ye</li>
                            <li>🏆 En yüksek skoru yap</li>
                        </ul>
                    </div>
                    <div style="background:rgba(255,255,255,0.05); padding:15px; border-radius:10px;">
                        <h4 style="color:#FF6B6B;">🎮 KONTROLLER</h4>
                        <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                            <span>⬆️ W / ↑</span><span>Yukarı</span>
                            <span>⬇️ S / ↓</span><span>Aşağı</span>
                            <span>⬅️ A / ←</span><span>Sol</span>
                            <span>➡️ D / →</span><span>Sağ</span>
                            <span>⏸️ Space</span><span>Duraklat</span>
                            <span>🔄 R</span><span>Yeniden Başlat</span>
                            <span>↩️ U</span><span>Geri Al</span>
                            <span>❓ H</span><span>Yardım</span>
                        </div>
                    </div>
                </div>
                <div style="background:rgba(102,126,234,0.2); padding:10px; border-radius:10px;">
                    <p>💡 <b>İpucu:</b> Ardışık nokta toplayarak <b>KOMBO</b> yapın! Kombolar size ekstra puan kazandırır.</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("✅ Anladım, başlayalım!", use_container_width=True):
                st.session_state.show_tutorial = False
                st.rerun()

def show_pause_menu():
    st.markdown("""
    <div style="position:fixed; top:0; left:0; width:100%; height:100%; background:rgba(0,0,0,0.85); z-index:2000; display:flex; align-items:center; justify-content:center; backdrop-filter:blur(5px);">
        <div style="background:linear-gradient(135deg, #1a1a2e, #16213e); padding:40px; border-radius:20px; text-align:center; color:white; max-width:400px; width:90%; box-shadow:0 0 50px rgba(102,126,234,0.3); border:1px solid rgba(102,126,234,0.2);">
            <h1 style="color:#FFD700;">⏸️ OYUN DURAKLATILDI</h1>
            <div style="margin:20px 0;">
                <p>📊 Skor: {st.session_state.score}</p>
                <p>🎯 Seviye: {st.session_state.level}</p>
                <p>👻 Yenilen Hayalet: {st.session_state.ghosts_eaten}</p>
                <p>⭐ Kombinasyon: {st.session_state.combo_counter}</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("▶️ Devam Et", key="resume_game", use_container_width=True):
            st.session_state.pause_menu_active = False
            st.session_state.paused = False
            st.rerun()
    with col2:
        if st.button("🔄 Yeniden Başlat", key="restart_game", use_container_width=True):
            st.session_state.pause_menu_active = False
            st.session_state.paused = False
            st.session_state.game_over = False
            initialize_game()
            st.rerun()
    with col3:
        if st.button("🏠 Ana Menü", key="main_menu", use_container_width=True):
            st.session_state.pause_menu_active = False
            st.session_state.paused = False
            st.session_state.show_doodle = True
            st.rerun()

def show_keyboard_shortcuts():
    with st.expander("⌨️ KLAVYE KISAYOLLARI", expanded=False):
        st.markdown("""
        <div style="background:#1a1a2e; padding:15px; border-radius:10px; color:white; border:1px solid #667eea;">
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
                <div><b>W / ↑</b> → Yukarı</div>
                <div><b>S / ↓</b> → Aşağı</div>
                <div><b>A / ←</b> → Sol</div>
                <div><b>D / →</b> → Sağ</div>
                <div><b>Space</b> → Duraklat</div>
                <div><b>R</b> → Yeniden Başlat</div>
                <div><b>U</b> → Geri Al</div>
                <div><b>H</b> → Yardım/Rehber</div>
                <div><b>M</b> → Müzik Aç/Kapat</div>
                <div><b>P</b> → Pause Menüsü</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_daily_challenge():
    if st.session_state.daily_challenge is None:
        challenges = [
            {'type': 'score', 'target': random.randint(200, 500), 'reward': 100},
            {'type': 'ghosts', 'target': random.randint(3, 8), 'reward': 150},
            {'type': 'combo', 'target': random.randint(5, 15), 'reward': 200}
        ]
        st.session_state.daily_challenge = random.choice(challenges)
        st.session_state.daily_challenge_completed = False
    challenge = st.session_state.daily_challenge
    if not st.session_state.daily_challenge_completed:
        st.sidebar.markdown("""
        <div style="background: linear-gradient(135deg, #FF6B6B, #FFA500); padding:15px; border-radius:10px; color:white; text-align:center;">
            <h4>🎯 GÜNLÜK CHALLENGE</h4>
        """, unsafe_allow_html=True)
        if challenge['type'] == 'score':
            st.sidebar.write(f"⭐ {challenge['target']} puan topla")
            progress = min(100, int(st.session_state.score / challenge['target'] * 100))
        elif challenge['type'] == 'ghosts':
            st.sidebar.write(f"👻 {challenge['target']} hayalet ye")
            progress = min(100, int(st.session_state.ghosts_eaten / challenge['target'] * 100))
        else:
            st.sidebar.write(f"⚡ {challenge['target']} komboya ulaş")
            progress = min(100, int(st.session_state.combo_counter / challenge['target'] * 100))
        st.sidebar.progress(progress/100, text=f"%{progress} tamamlandı")
        st.sidebar.write(f"🎁 Ödül: +{challenge['reward']} puan")
        st.sidebar.markdown("</div>", unsafe_allow_html=True)
        if progress >= 100 and not st.session_state.daily_challenge_completed:
            st.session_state.daily_challenge_completed = True
            st.session_state.score += challenge['reward']
            add_notification(f"🎉 Günlük challenge tamamlandı! +{challenge['reward']} puan")
            st.rerun()
    else:
        st.sidebar.success("✅ Günlük challenge tamamlandı!")

def skin_shop():
    st.write("### 🛍️ Skin Mağazası")
    st.write(f"💰 Mevcut Puan: {st.session_state.score}")
    skins = {
        'classic': {'name': 'Klasik', 'price': 0, 'unlocked': 'classic' in st.session_state.unlocked_skins, 'emoji': '🟡'},
        'meral': {'name': 'MERAL', 'price': 0, 'unlocked': 'meral' in st.session_state.unlocked_skins, 'emoji': '🟠'},
        'gold': {'name': 'Altın', 'price': 500, 'unlocked': 'gold' in st.session_state.unlocked_skins, 'emoji': '🌟'},
        'neon': {'name': 'Neon', 'price': 300, 'unlocked': 'neon' in st.session_state.unlocked_skins, 'emoji': '💚'},
        'retro': {'name': 'Retro', 'price': 200, 'unlocked': 'retro' in st.session_state.unlocked_skins, 'emoji': '🟠'}
    }
    for skin_id, skin in skins.items():
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.write(f"{skin['emoji']} **{skin['name']}**")
        with col2:
            if skin['unlocked']:
                st.success("✅ Sahip")
            else:
                st.write(f"💰 {skin['price']} puan")
        with col3:
            if skin['unlocked']:
                if st.button(f"🎨 Kullan", key=f"use_{skin_id}"):
                    st.session_state.current_skin = skin_id
                    add_notification(f"🎨 {skin['name']} skin aktif!")
                    st.rerun()
            else:
                if st.button(f"🛒 Satın Al", key=f"buy_{skin_id}"):
                    if st.session_state.score >= skin['price']:
                        st.session_state.score -= skin['price']
                        st.session_state.unlocked_skins.append(skin_id)
                        st.rerun()
                    else:
                        st.error("Yeterli puan yok!")

def maze_editor():
    st.write("### 🎨 Labirent Tasarımcısı")
    if 'edit_mode' not in st.session_state:
        st.session_state.edit_mode = False
    if 'custom_maze' not in st.session_state:
        st.session_state.custom_maze = None
    if st.session_state.custom_maze is None:
        size = st.session_state.grid_size
        st.session_state.custom_maze = np.ones((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                if i == 0 or i == size-1 or j == 0 or j == size-1:
                    st.session_state.custom_maze[i, j] = 1
                elif i % 2 == 1 and j % 2 == 1:
                    st.session_state.custom_maze[i, j] = 0
    if st.session_state.edit_mode:
        st.info("✏️ Hücrelere tıklayarak duvar/boşluk değiştir")
        size = st.session_state.custom_maze.shape[0]
        for i in range(size):
            cols = st.columns(min(8, size))
            for j, col in enumerate(cols):
                if j < size:
                    value = st.session_state.custom_maze[i, j]
                    label = "🧱" if value == 1 else "⬜"
                    if col.button(label, key=f"cell_{i}_{j}", use_container_width=True):
                        st.session_state.custom_maze[i, j] = 1 - value
                        st.rerun()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Kaydet ve Oyna", use_container_width=True):
                st.session_state.maze = st.session_state.custom_maze.copy()
                st.session_state.edit_mode = False
                initialize_game()
                st.rerun()
        with col2:
            if st.button("❌ İptal", use_container_width=True):
                st.session_state.edit_mode = False
                st.rerun()
    else:
        if st.button("✏️ Editörü Aç", use_container_width=True):
            st.session_state.edit_mode = True
            st.rerun()

def multiplayer_mode():
    st.write("### 👥 Çok Oyunculu Mod")
    st.session_state.multiplayer_enabled = st.toggle("🔓 Aktifleştir", key="mp_toggle")
    if st.session_state.multiplayer_enabled:
        st.info("👥 Çok oyunculu mod aktif!")
        col1, col2 = st.columns(2)
        with col1:
            st.write("🟡 Player 1: WASD ile kontrol")
        with col2:
            st.write("🟢 Player 2: Ok tuşları ile kontrol")

def voice_control():
    st.write("### 🗣️ Sesli Kontrol")
    voice_cmds = ['yukari', 'asagi', 'sol', 'sag', 'dur']
    voice_input = st.text_input("🎤 Komut yazın:", key="voice_input")
    if voice_input and voice_input in voice_cmds:
        if voice_input == 'dur':
            st.session_state.paused = not st.session_state.paused
        else:
            move_map = {'yukari': 'w', 'asagi': 's', 'sol': 'a', 'sag': 'd'}
            move_player(move_map[voice_input])
        st.success(f"✅ Komut: {voice_input}")
        st.rerun()

def show_achievements():
    st.write("### 🏅 Başarımlar")
    achievements = {
        'first_dot': "🎯 İlk Nokta - İlk noktayı topla",
        'ghost_hunter': "👻 Hayalet Avcısı - 5 hayalet ye",
        'speed_demon': "⚡ Hız Şeytanı - 10 komboya ulaş",
        'marathon': "🏃 Maraton - 1000 hamle yap",
        'perfect_game': "⭐ Mükemmel Oyun - Tüm noktaları topla",
        'level_master': "🏆 Seviye Ustası - Seviye 10'a ulaş"
    }
    for key, name in achievements.items():
        if st.session_state.achievements.get(key, False):
            st.success(f"✅ {name}")
        else:
            st.info(f"⏳ {name}")

def show_project_ideas():
    st.write("### 🚀 Proje Önerileri")
    projects = [
        {'name': 'Akıllı Robot Labirent Çözücü', 'desc': 'Robotun labirenti otonom çözmesi', 'diff': 'Orta'},
        {'name': 'Yapay Zeka ile Hayalet Avcısı', 'desc': 'Ghost AI sistemini geliştir', 'diff': 'Zor'},
        {'name': 'Web Tabanlı Çok Oyunculu Pac-Man', 'desc': 'Çok oyunculu web platformu', 'diff': 'Zor'}
    ]
    if 'project_ideas' not in st.session_state or not st.session_state.project_ideas:
        st.session_state.project_ideas = projects
    if st.button("🔄 Yeni Fikirler", use_container_width=True):
        st.session_state.project_ideas = random.sample(projects, 3)
        st.rerun()
    for project in st.session_state.project_ideas:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#667eea,#764ba2);padding:15px;border-radius:10px;margin:10px 0;color:white;">
            <h4>🚀 {project['name']}</h4>
            <p>{project['desc']}</p>
            <span style="background:rgba(255,255,255,0.2);padding:3px 10px;border-radius:15px;">📊 {project['diff']}</span>
        </div>
        """, unsafe_allow_html=True)

def ai_training():
    st.write("### 🧠 AI Eğitimi")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Q-Table Boyutu", len(st.session_state.q_table))
    with col2:
        st.metric("Eğitim Episodu", st.session_state.q_learning['episode_count'])
    if st.button("🧠 Eğitimi Başlat/Durdur", use_container_width=True):
        st.session_state.q_learning['training_mode'] = not st.session_state.q_learning['training_mode']
        st.rerun()
    if st.session_state.q_learning['training_mode']:
        st.info("🧠 Eğitim modu aktif!")

# ============================================
# SESSION STATE (EN SONA, FONKSİYONLAR TANIMLANDIKTAN SONRA)
# ============================================

def init_session_state():
    if 'game_initialized' not in st.session_state:
        st.session_state.game_initialized = False
        st.session_state.show_doodle = True
        st.session_state.show_tutorial = True
        st.session_state.game_mode = 'classic'
        st.session_state.grid_size = 12
        st.session_state.ai_difficulty = 'Medium (Chase Player)'
        st.session_state.game_speed = 0.3
        st.session_state.camera_angle = 0
        st.session_state.weather_effect = 'clear'
        st.session_state.color_palette = 'MERAL Doodle'
        st.session_state.player_name = "Meral Robotik"
        st.session_state.score = 0
        st.session_state.lives = 3
        st.session_state.level = 1
        st.session_state.level_progress = 0
        st.session_state.combo_counter = 0
        st.session_state.combo_multiplier = 1
        st.session_state.ghosts_eaten = 0
        st.session_state.move_counter = 0
        st.session_state.total_dots_collected = 0
        st.session_state.paused = False
        st.session_state.game_over = False
        st.session_state.game_won = False
        st.session_state.power_mode = False
        st.session_state.power_timer = 0.0
        st.session_state.shield = False
        st.session_state.magnet = False
        st.session_state.double_points = False
        st.session_state.screen_shake = 0
        st.session_state.audio_enabled = True
        st.session_state.particle_effects = True
        st.session_state.background_music = False
        st.session_state.music_volume = 0.5
        st.session_state.sfx_volume = 0.7
        st.session_state.ghost_scatter_mode = False
        st.session_state.ghost_scatter_timer = 0
        st.session_state.fruit_spawned = False
        st.session_state.fruit_position = None
        st.session_state.fruit_type = None
        st.session_state.fruit_timer = 0
        st.session_state.fruit_value = 0
        st.session_state.bonus_dot_positions = []
        st.session_state.notifications = []
        st.session_state.particles = []
        st.session_state.power_ups = []
        st.session_state.special_items = []
        st.session_state.event_active = False
        st.session_state.event_timer = 0
        st.session_state.special_events = []
        st.session_state.star_field = []
        st.session_state.achievements = {
            'first_dot': False, 'ghost_hunter': False, 'speed_demon': False,
            'marathon': False, 'perfect_game': False, 'level_master': False
        }
        st.session_state.leaderboard = []
        st.session_state.high_score = 0
        st.session_state.high_score_name = ""
        st.session_state.pacman_direction = 'right'
        st.session_state.pacman_mouth_open = True
        st.session_state.pacman_mouth_timer = 0
        st.session_state.pacman_death_animation = False
        st.session_state.pacman_death_timer = 0
        st.session_state.start_animation = False
        st.session_state.start_timer = 0
        st.session_state.start_text = ""
        st.session_state.show_level_up = False
        st.session_state.level_up_timer = 0
        st.session_state.show_score_animation = False
        st.session_state.score_animation_text = ""
        st.session_state.score_animation_timer = 0
        st.session_state.pause_menu_active = False
        st.session_state.ghost_wave_offset = 0
        st.session_state.wakka_alternate = False
        st.session_state.wakka_sound = False
        st.session_state.power_sound = False
        st.session_state.ghost_sound = False
        st.session_state.level_sound = False
        st.session_state.game_over_sound = False
        st.session_state.win_sound = False
        st.session_state.combo_sound = False
        st.session_state.start_sound = True
        st.session_state.last_move_time = time.time()
        st.session_state.maze = None
        st.session_state.player_pos = [1, 1]
        st.session_state.dots = []
        st.session_state.power_pellets = []
        st.session_state.ghosts = []
        st.session_state.move_history = []
        st.session_state.undo_available = False
        st.session_state.current_skin = 'classic'
        st.session_state.unlocked_skins = ['classic', 'meral']
        st.session_state.multiplayer_enabled = False
        st.session_state.daily_challenge = None
        st.session_state.daily_challenge_completed = False
        st.session_state.project_ideas = []
        st.session_state.db_initialized = False
        st.session_state.q_table = {}
        st.session_state.q_learning = {
            'learning_rate': 0.1,
            'discount_factor': 0.9,
            'exploration_rate': 0.2,
            'training_mode': False,
            'episode_count': 0
        }
        load_high_score()   # ← artık yukarıda tanımlı, sorun yok

# ============================================
# ANA UYGULAMA
# ============================================

def main():
    st.set_page_config(
        page_title="Maze Chase - MERAL ROBOTİK",
        page_icon="🤖",
        layout="wide"
    )
    init_database()
    if not st.session_state.game_initialized:
        initialize_game()
    if st.session_state.show_doodle:
        st.markdown(create_meral_doodle_html(), unsafe_allow_html=True)
        if st.button("🚀 OYNA", key="doodle_start"):
            st.session_state.show_doodle = False
            initialize_game()
            st.rerun()
        st.stop()
    if st.session_state.show_tutorial:
        show_tutorial()
    if st.session_state.pause_menu_active:
        show_pause_menu()
    with st.sidebar:
        st.title("🎮 Maze Chase")
        st.caption("🤖 MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ")
        st.session_state.player_name = st.text_input("👤 Oyuncu Adı", st.session_state.player_name)
        st.divider()
        st.session_state.grid_size = st.slider("📐 Labirent Boyutu", 8, 18, st.session_state.grid_size)
        st.session_state.ai_difficulty = st.selectbox("🧠 AI Zorluk", ['Easy (Random)', 'Medium (Chase Player)', 'Hard (Shortest Path)'])
        st.session_state.game_speed = st.slider("⚡ Oyun Hızı", 0.1, 0.5, st.session_state.game_speed, 0.05)
        st.session_state.camera_angle = st.slider("🎥 3D Kamera Açısı", -30, 30, 0)
        st.session_state.weather_effect = st.selectbox("🌤️ Hava Durumu", ['clear', 'rain', 'fog', 'night'], format_func=lambda x: {'clear': '☀️ Açık', 'rain': '🌧️ Yağmurlu', 'fog': '🌫️ Sisli', 'night': '🌙 Gece'}[x])
        st.divider()
        st.session_state.color_palette = st.selectbox("🎨 Renk Teması", ['MERAL Doodle', 'Retro', 'Neon', 'Daylight', 'Custom'])
        st.session_state.particle_effects = st.toggle("✨ Partiküller", st.session_state.particle_effects)
        st.session_state.audio_enabled = st.toggle("🔊 Sesler", st.session_state.audio_enabled)
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.paused = st.toggle("⏸️ Duraklat")
        with col2:
            if st.button("🔄 Yeni Oyun", use_container_width=True):
                initialize_game()
                st.rerun()
        if st.session_state.undo_available:
            if st.button("↩️ Geri Al", use_container_width=True):
                if st.session_state.move_history:
                    last_move = st.session_state.move_history.pop()
                    st.session_state.player_pos = last_move['from']
                    st.session_state.score = max(0, st.session_state.score - 10)
                    st.session_state.undo_available = bool(st.session_state.move_history)
                    st.rerun()
        st.divider()
        st.header("🏆 Liderlik")
        df = get_leaderboard(5)
        if not df.empty:
            for i, row in df.iterrows():
                st.write(f"{i+1}. {row['player_name']}: {row['score']}")
        else:
            st.write("Henüz skor yok!")
        st.divider()
        show_daily_challenge()
    st.title("🐭 Maze Chase Game")
    st.caption("MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ | Tüm Özellikler Çalışır")
    if st.session_state.high_score > 0:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#FFD700,#FF6B00);padding:10px 20px;border-radius:10px;text-align:center;color:white;margin-bottom:10px;box-shadow:0 0 30px rgba(255,215,0,0.3);">
            🏆 YÜKSEK SKOR: {st.session_state.high_score} ({st.session_state.high_score_name})
        </div>
        """, unsafe_allow_html=True)
    render_game_state()
    if st.session_state.game_over:
        st.error("💀 Oyun Bitti!")
        if st.session_state.score > st.session_state.high_score:
            st.success("🏆 YENİ YÜKSEK SKOR!")
            save_high_score()
        if st.button("🔄 Tekrar Oyna", use_container_width=True):
            st.session_state.game_over = False
            initialize_game()
            st.rerun()
        st.stop()
    if st.session_state.game_won:
        st.success("🎉 Tebrikler! Kazandınız!")
        if st.session_state.score > st.session_state.high_score:
            st.success("🏆 YENİ YÜKSEK SKOR!")
            save_high_score()
        save_score(st.session_state.player_name, st.session_state.score, st.session_state.grid_size, st.session_state.ai_difficulty)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Tekrar Oyna", key="win_play", use_container_width=True):
                st.session_state.game_won = False
                initialize_game()
                st.rerun()
        with col2:
            if st.button("🏠 Ana Menü", key="win_menu", use_container_width=True):
                st.session_state.game_won = False
                st.session_state.show_doodle = True
                st.rerun()
        st.stop()
    if st.session_state.show_score_animation:
        st.markdown(f"""
        <div style="position:fixed;top:30%;left:50%;transform:translateX(-50%);color:#FFD700;font-size:2.5em;font-weight:bold;text-shadow:0 0 30px #FFD700;animation:scoreFloat 1s ease-out forwards;z-index:999;">
            {st.session_state.score_animation_text}
        </div>
        <style>@keyframes scoreFloat{{0%{{opacity:1;transform:translateX(-50%) translateY(0) scale(0.5);}}100%{{opacity:0;transform:translateX(-50%) translateY(-100px) scale(1.5);}}}}</style>
        """, unsafe_allow_html=True)
        if st.session_state.score_animation_timer < 20:
            st.session_state.score_animation_timer += 1
            time.sleep(0.05)
            st.rerun()
        else:
            st.session_state.show_score_animation = False
            st.session_state.score_animation_timer = 0
            st.rerun()
    if st.session_state.start_animation:
        texts = ['3', '2', '1', 'GO!']
        idx = st.session_state.start_timer // 15
        if idx < len(texts):
            st.session_state.start_text = texts[idx]
        st.session_state.start_timer += 1
        if st.session_state.start_timer > 60:
            st.session_state.start_animation = False
            st.session_state.start_text = ""
        else:
            st.markdown(f"""
            <div style="position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);font-size:8em;font-weight:bold;color:#FFD700;text-shadow:0 0 50px rgba(255,215,0,0.8);z-index:1000;animation:startPulse 0.5s ease-out;">
                {st.session_state.start_text}
            </div>
            <style>@keyframes startPulse{{0%{{transform:translate(-50%,-50%) scale(2);opacity:0;}}100%{{transform:translate(-50%,-50%) scale(1);opacity:1;}}}}</style>
            """, unsafe_allow_html=True)
            time.sleep(0.1)
            st.rerun()
    if st.session_state.show_level_up:
        st.markdown(f"""
        <div style="position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);background:linear-gradient(135deg,#667eea,#764ba2);padding:40px 60px;border-radius:20px;text-align:center;color:white;box-shadow:0 0 100px rgba(102,126,234,0.8);z-index:1000;animation:levelUpPop 0.5s ease-out;">
            <span style="font-size:4em;">🎉</span>
            <h1>SEVİYE {st.session_state.level}!</h1>
            <p style="font-size:1.2em;">+{st.session_state.level * 50} bonus puan!</p>
        </div>
        <style>@keyframes levelUpPop{{0%{{transform:translate(-50%,-50%) scale(0.3);opacity:0;}}100%{{transform:translate(-50%,-50%) scale(1);opacity:1;}}}}</style>
        """, unsafe_allow_html=True)
        if st.session_state.level_up_timer < 30:
            st.session_state.level_up_timer += 1
            time.sleep(0.05)
            st.rerun()
        else:
            st.session_state.show_level_up = False
            st.session_state.level_up_timer = 0
            st.rerun()
    key_input = st.text_input("🎮 Kontrol (WASD)", "", key="key_input")
    if key_input:
        if key_input.lower() == 'space':
            st.session_state.paused = not st.session_state.paused
            if st.session_state.paused:
                st.session_state.pause_menu_active = True
            st.rerun()
        elif key_input.lower() == 'r':
            initialize_game()
            st.rerun()
        elif key_input.lower() == 'h':
            st.session_state.show_tutorial = not st.session_state.show_tutorial
            st.rerun()
        elif key_input.lower() == 'p':
            st.session_state.pause_menu_active = True
            st.session_state.paused = True
            st.rerun()
        elif key_input.lower() == 'm':
            st.session_state.background_music = not st.session_state.background_music
            st.rerun()
        else:
            move_player(key_input.lower())
            st.session_state.key_input = ""
            st.rerun()
    if st.session_state.maze is not None:
        st.markdown(create_maze_html(), unsafe_allow_html=True)
    if st.session_state.particle_effects:
        update_particles()
    st.write("### 🎮 Kontroller")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("⬆️", use_container_width=True):
            move_player('w')
            st.rerun()
    with col2:
        ca, cb, cc = st.columns(3)
        with ca:
            if st.button("⬅️", use_container_width=True):
                move_player('a')
                st.rerun()
        with cb:
            if st.button("⏭️ Adım", use_container_width=True):
                if not st.session_state.paused:
                    move_ghosts()
                    check_ghost_collision()
                    st.rerun()
        with cc:
            if st.button("➡️", use_container_width=True):
                move_player('d')
                st.rerun()
    with col3:
        if st.button("⬇️", use_container_width=True):
            move_player('s')
            st.rerun()
    show_keyboard_shortcuts()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption(f"📊 Hamle: {st.session_state.move_counter}")
    with col2:
        st.caption(f"🎯 Komb: {st.session_state.combo_counter} (x{st.session_state.combo_multiplier})")
    with col3:
        st.caption(f"👻 Yenilen: {st.session_state.ghosts_eaten}")
    if st.session_state.audio_enabled:
        if st.session_state.get('wakka_sound', False):
            audio = generate_wakka_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.wakka_sound = False
        if st.session_state.get('power_sound', False):
            audio = generate_power_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.power_sound = False
        if st.session_state.get('ghost_sound', False):
            audio = generate_ghost_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.ghost_sound = False
        if st.session_state.get('level_sound', False):
            audio = generate_level_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.level_sound = False
        if st.session_state.get('game_over_sound', False):
            audio = generate_game_over_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.game_over_sound = False
        if st.session_state.get('win_sound', False):
            audio = generate_win_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.win_sound = False
        if st.session_state.get('combo_sound', False):
            audio = generate_combo_sound()
            st.audio(audio, format="audio/wav", autoplay=True)
            st.session_state.combo_sound = False
    if not st.session_state.paused and not st.session_state.game_over and not st.session_state.game_won:
        if time.time() - st.session_state.last_move_time > st.session_state.game_speed:
            move_ghosts()
            check_ghost_collision()
            update_scatter_mode()
            st.session_state.last_move_time = time.time()
            st.rerun()
    if not st.session_state.game_over and not st.session_state.game_won:
        if len(st.session_state.dots) == 0 and len(st.session_state.power_pellets) == 0:
            st.session_state.game_won = True
            st.session_state.score += 500
            if st.session_state.score > st.session_state.high_score:
                st.session_state.high_score = st.session_state.score
                st.session_state.high_score_name = st.session_state.player_name
                save_high_score()
            save_score(st.session_state.player_name, st.session_state.score, st.session_state.grid_size, st.session_state.ai_difficulty)
            add_notification("🎉 Labirenti tamamladın! +500 bonus!")
            st.rerun()
    st.divider()
    st.header("🚀 Gelişmiş Özellikler")
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "🎯 Proje Üret", "👥 Çok Oyunculu", "🗣️ Sesli Kontrol", "🧠 AI Eğitimi",
        "🏅 Başarımlar", "🎨 Skin Mağazası", "🏗️ Labirent Editörü", "📊 İstatistikler"
    ])
    with tab1:
        show_project_ideas()
    with tab2:
        multiplayer_mode()
    with tab3:
        voice_control()
    with tab4:
        ai_training()
    with tab5:
        show_achievements()
    with tab6:
        skin_shop()
    with tab7:
        maze_editor()
    with tab8:
        st.write("### 📊 Oyun İstatistikleri")
        st.write(f"Toplam Puan: {st.session_state.score}")
        st.write(f"Toplam Nokta: {st.session_state.total_dots_collected}")
        st.write(f"Toplam Hayalet: {st.session_state.ghosts_eaten}")
        st.write(f"Toplam Hamle: {st.session_state.move_counter}")
        st.write(f"Maksimum Komb: {st.session_state.combo_counter}")

if __name__ == "__main__":
    main()