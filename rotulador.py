import cv2
import os
import numpy as np

# --- CONFIGURAÇÕES ---
IMAGES_DIR = 'meu_dataset/images/train'
LABELS_DIR = 'meu_dataset/labels/train'
os.makedirs(LABELS_DIR, exist_ok=True)

# Definição de Cores (BGR)
GREEN = (0, 255, 0)      # Classe 0 (2016)
WHITE = (255, 255, 255)  # Classe 1 (2025)
YELLOW = (0, 255, 255)   # Classe 2 (2026)

# Dimensões da Interface
HEADER_H = 90  # Espaço extra no topo
FOOTER_H = 40  # Espaço extra no rodapé

# Mapeamento de Classes
CLASS_INFO = {
    0: {"name": "2016", "color": GREEN},
    1: {"name": "2025", "color": WHITE},
    2: {"name": "2026", "color": YELLOW}
}

# Variáveis Globais
current_class = 0
drawing = False
ix, iy = -1, -1
mouse_x, mouse_y = 0, 0
temp_rect = None
rects = []
totals = {0: 0, 1: 0, 2: 0}

def count_all_labels(labels_dir):
    counts = {0: 0, 1: 0, 2: 0}
    if not os.path.exists(labels_dir): return counts
    label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
    for file in label_files:
        try:
            with open(os.path.join(labels_dir, file), 'r') as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        cls = int(parts[0])
                        if cls in counts: counts[cls] += 1
        except: continue
    return counts

def yolo_to_pix(yolo_coords, img_w, img_h):
    cls, x_c, y_c, w, h = yolo_coords
    x1 = int((x_c - w/2) * img_w)
    y1 = int((y_c - h/2) * img_h)
    x2 = int((x_c + w/2) * img_w)
    y2 = int((y_c + h/2) * img_h)
    return int(cls), x1, y1, x2, y2

def save_yolo(label_path, boxes, img_w, img_h):
    try:
        with open(label_path, 'w') as f:
            for box in boxes:
                cls, x1, y1, x2, y2, _ = box
                xmin, xmax = min(x1, x2), max(x1, x2)
                ymin, ymax = min(y1, y2), max(y1, y2)
                x_c = ((xmin + xmax) / 2.0) / img_w
                y_c = ((ymin + ymax) / 2.0) / img_h
                w = (xmax - xmin) / img_w
                h = (ymax - ymin) / img_h
                f.write(f"{cls} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
        return True
    except Exception as e:
        print(f"Erro ao salvar: {e}"); return False

def draw_event(event, x, y, flags, param):
    global ix, iy, drawing, temp_rect, rects, mouse_x, mouse_y
    # Ajusta o mouse para coordenadas da imagem (subtraindo o cabeçalho)
    mouse_x = x
    mouse_y = y - HEADER_H 
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if HEADER_H <= y < (HEADER_H + param['h_img']):
            drawing = True
            ix, iy = mouse_x, mouse_y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing: temp_rect = (ix, iy, mouse_x, mouse_y)
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            # Limita o retângulo às bordas da imagem
            mx = max(0, min(mouse_x, param['w_img']))
            my = max(0, min(mouse_y, param['h_img']))
            color = CLASS_INFO[current_class]["color"]
            rects.append((current_class, ix, iy, mx, my, color))
            temp_rect = None

# Listar imagens e contagem inicial
imagens = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
idx = 0
totals = count_all_labels(LABELS_DIR)

cv2.namedWindow('Rotulagem FRC')

while 0 <= idx < len(imagens):
    nome_img = imagens[idx]
    img_path = os.path.join(IMAGES_DIR, nome_img)
    label_path = os.path.join(LABELS_DIR, nome_img.rsplit('.', 1)[0] + '.txt')
    
    img_raw = cv2.imread(img_path)
    if img_raw is None: idx += 1; continue
    h_img, w_img, _ = img_raw.shape
    
    # Atualiza callback com dimensões da imagem atual
    cv2.setMouseCallback('Rotulagem FRC', draw_event, {'h_img': h_img, 'w_img': w_img})
    
    rects = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.split()
                if len(parts) == 5:
                    cls, x1, y1, x2, y2 = yolo_to_pix(list(map(float, parts)), w_img, h_img)
                    cls = int(cls)
                    color = CLASS_INFO[cls]["color"] if cls in CLASS_INFO else (127,127,127)
                    rects.append((cls, x1, y1, x2, y2, color))

    while True:
        # Cria Canvas com espaço extra
        canvas = np.zeros((h_img + HEADER_H + FOOTER_H, w_img, 3), dtype=np.uint8)
        canvas[HEADER_H:HEADER_H+h_img, 0:w_img] = img_raw # Coloca imagem no centro
        
        current_color = CLASS_INFO[current_class]["color"]
        
        # --- Desenhar Interface no Canvas ---
        # Cabeçalho
        cv2.putText(canvas, f"IMAGEM {idx+1}/{len(imagens)}: {nome_img}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(canvas, f"SELECIONADO: {CLASS_INFO[current_class]['name']}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, current_color, 2)
        
        # Estatísticas (lado direito)
        off_x = w_img - 180
        cv2.putText(canvas, f"2016: {totals[0]}", (off_x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
        cv2.putText(canvas, f"2025: {totals[1]}", (off_x, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        cv2.putText(canvas, f"2026: {totals[2]}", (off_x, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
        
        # Rodapé
        footer = "[A/D] Navegar [R] Reset [K] Excluir [0,1,2] Classes [S] Salvar [Q] Sair"
        cv2.putText(canvas, footer, (10, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # --- Desenhar Bounding Boxes (Ajustadas com offset HEADER_H) ---
        for r in rects:
            cv2.rectangle(canvas, (r[1], r[2] + HEADER_H), (r[3], r[4] + HEADER_H), r[5], 2)
            cv2.putText(canvas, CLASS_INFO[r[0]]["name"], (r[1], r[2] + HEADER_H - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, r[5], 1)
        
        # Mira e Retângulo Temporário
        if HEADER_H <= (mouse_y + HEADER_H) < (HEADER_H + h_img):
            cv2.line(canvas, (mouse_x, HEADER_H), (mouse_x, HEADER_H + h_img), (100, 100, 100), 1)
            cv2.line(canvas, (0, mouse_y + HEADER_H), (w_img, mouse_y + HEADER_H), (100, 100, 100), 1)
        
        if temp_rect:
            cv2.rectangle(canvas, (temp_rect[0], temp_rect[1] + HEADER_H), 
                          (temp_rect[2], temp_rect[3] + HEADER_H), current_color, 2)

        cv2.imshow('Rotulagem FRC', canvas)
        key = cv2.waitKey(20) & 0xFF
        
        if key == ord('0'): current_class = 0
        elif key == ord('1'): current_class = 1
        elif key == ord('2'): current_class = 2
        elif key == ord('r'): rects = []
        elif key == ord('s'):
            if save_yolo(label_path, rects, w_img, h_img):
                print(f"Salvo: {nome_img}")
                totals = count_all_labels(LABELS_DIR)
        elif key == ord('k'):
            #confirm = input(f"EXCLUIR {nome_img}? (s/n): ")
            #if confirm.lower() == 's':
                if os.path.exists(img_path): os.remove(img_path)
                if os.path.exists(label_path): os.remove(label_path)
                imagens.pop(idx); totals = count_all_labels(LABELS_DIR)
                if idx >= len(imagens): idx = max(0, len(imagens) - 1)
                break
        elif key == ord('d'): idx += 1; break
        elif key == ord('a'): idx = max(0, idx - 1); break
        elif key == ord('q'): idx = -1; break

cv2.destroyAllWindows()