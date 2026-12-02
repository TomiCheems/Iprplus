"""Color-aware character segmentation of rectified plates."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PLATE_LENGTHS = {'蓝色': (7,), '绿色': (8,), '黑色': (7,), '黄色': (7,), '白色': (7, 9)}


def group_province_strokes(mask, stats, labels, components, expected):
    """Use the second glyph and the text row to bound the province character."""
    height, width = mask.shape
    if len(components) < expected - 1:
        return None
    tail = components[-(expected - 1):]
    second_x = tail[0][0]
    if not .12*width <= second_x <= .25*width:
        return None
    if any(a[2] > b[0] for a, b in zip(tail, tail[1:])):
        return None
    row_top = np.median([box[1] for box in tail])
    row_bottom = np.median([box[3] for box in tail])
    row_height = row_bottom-row_top
    fragments = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (x+w <= second_x and area >= max(3, round(row_height*.12))
                and .055*row_height <= h <= 1.18*row_height
                and y >= row_top-.16*row_height and y+h <= row_bottom+.16*row_height):
            fragments.append(index)
    if not fragments:
        return None
    x, y, w, h = cv2.boundingRect(np.isin(labels, fragments).astype(np.uint8))
    if not (.35*row_height <= w <= 1.15*row_height and .68*row_height <= h <= 1.25*row_height):
        return None
    if second_x-(x+w) < max(1, round(height*.025)):
        return None
    return [[x,y,x+w,y+h], *tail], fragments


def _segment_components(image, color, expected, *, diagnostics=None, _recover_province=False,
            _use_province_grouping=True):
    supported = (color, expected) in (('蓝色', 7), ('绿色', 8))
    if not supported and diagnostics is None:
        raise ValueError('Unsupported plate layout; manual review required')
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mode = cv2.THRESH_BINARY if color == '蓝色' else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)[1]
    # Restrict analysis to the lettering band, avoiding the border and bolts.
    mask[:round(h*(.19 if color == '蓝色' else .12))] = 0
    mask[round(h*.85):] = 0
    mask[:, :round(w*.01)] = 0
    mask[:, round(w*.995):] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    components = []
    clean = np.zeros_like(mask)
    for label in range(1, n):
        x, y, cw, ch, area = map(int, stats[label])
        near_side = x <= w*.035 or x+cw >= w*.965
        if color == '蓝色' and near_side and cw <= h*.065 and ch >= h*.42:
            mask[labels == label] = 0
            stats[label, cv2.CC_STAT_AREA] = 0
            continue
        # A detached top stroke makes the main body of the province glyph
        # shorter. Accept a shorter body only within the first blue-plate slot.
        min_height = .32 if _recover_province and x+cw <= w*.15 else .38
        if ch >= h*min_height and area >= h*w*.002 and cw < w*.2:
            components.append([x, y, x+cw, y+ch])
            clean[labels == label] = 255
    components.sort()
    if diagnostics is not None:
        if color not in ('蓝色', '绿色'):
            # Show both polarities when the plate color is unknown.
            bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            diagnostics.update(mask=bright, clean=cv2.bitwise_not(bright),
                               mask_kind='both_polarities', boxes=[])
        else:
            diagnostics.update(mask=mask, clean=clean, mask_kind='components',
                               boxes=[box.copy() for box in components])
    if not supported:
        raise ValueError('Unsupported plate layout; manual review required')
    grouped = (group_province_strokes(mask, stats, labels, components, expected)
               if _use_province_grouping else None)
    if grouped is not None:
        components, fragments = grouped
        clean[:, :components[1][0]] = 0
        clean[np.isin(labels, fragments)] = 255
    # Join disconnected Chinese radicals (or broken strokes) only across
    # small gaps. Never split the entire plate into equal-width slots.
    while len(components) > expected:
        gaps = [components[i+1][0]-components[i][2] for i in range(len(components)-1)]
        i = int(np.argmin(gaps))
        if gaps[i] > h*.09:
            raise ValueError('Too many glyph-like components; manual review required')
        a, b = components[i:i+2]
        components[i:i+2] = [[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]]
    if len(components) != expected:
        if color == '蓝色' and len(components) == expected - 1 and not _recover_province:
            return _segment_components(image, color, expected, diagnostics=diagnostics,
                           _recover_province=True, _use_province_grouping=_use_province_grouping)
        raise ValueError(f'Found {len(components)} glyphs, expected {expected}; no forced labels')
    # A Chinese province glyph can have a short detached left radical (氵).
    # Recover it from the first-character margin without accepting separators.
    first = components[0]
    for x,y,cw,ch,area in (stats[1:] if grouped is None else ()):
        if x+cw <= first[0] and first[0]-(x+cw) <= h*.15 and ch >= h*.22 and area >= h*w*.002:
            first[0] = int(min(first[0],x))
    # Province glyphs such as 京 have a detached roof and lower strokes.
    # Merge nearby fragments in both axes, bounded by the next character.
    for x,y,cw,ch,area in (stats[1:] if grouped is None else ()):
        if (area >= h*w*.002 and ch >= h*(.05 if color == '蓝色' else .08) and
                x < first[2]+h*.10 and x+cw > first[0]-h*.10 and
                x+cw < components[1][0]):
            first[:] = [int(min(first[0],x)),int(min(first[1],y)),
                        int(max(first[2],x+cw)),int(max(first[3],y+ch))]
    heights = [b[3]-b[1] for b in components]
    if diagnostics is not None:
        diagnostics['boxes'] = components
    if max(heights) / min(heights) > 1.6:
        if grouped is not None:
            return _segment_components(image, color, expected, diagnostics=diagnostics, _use_province_grouping=False)
        raise ValueError('Inconsistent character heights; manual review required')
    # A wide merged component can make every exported crop include a neighbor.
    frame_width = max(box[2]-box[0] for box in components) + 2*max(2, round(h*.03))
    for a, b in zip(components, components[1:]):
        right_a = (a[0]+a[2]-frame_width)//2 + frame_width
        left_b = (b[0]+b[2]-frame_width)//2
        if max(right_a-b[0], a[2]-left_b) > max(2, round(h*.04)):
            if grouped is not None:
                return _segment_components(image, color, expected, diagnostics=diagnostics, _use_province_grouping=False)
            raise ValueError('Character crop overlaps a neighboring glyph; manual review required')
    return components, mask, clean


def projection_boxes(mask, expected, *, robust=False, shift=0.0, stretch=1.0):
    """Find low-ink cuts near the expected character gaps."""
    height, width = mask.shape
    pitch = width / (expected + .7)
    projection = np.count_nonzero(mask, axis=0)
    if robust:
        projection = np.count_nonzero(mask[round(.24*height):round(.76*height)], axis=0)
    starts = [round(width*.012)]
    for index in range(1, expected):
        position = (index + (.40 if index >= 2 else .04)) * pitch
        if robust and expected == 8:
            nominal = .144 if index == 1 else .282+(index-2)*.115
            position = width*(.5+(nominal-.5)*stretch+shift)
        candidates = np.arange(max(starts[-1]+1, round(position-.26*pitch)),
                               min(width-1, round(position+.26*pitch))+1)
        if not candidates.size:
            return None
        cost = projection[candidates] + np.abs(candidates-position)*height/(4*pitch)
        cut = int(candidates[np.argmin(cost)])
        if projection[cut] > (.16 if robust else .10)*height:
            return None
        starts.append(cut)
    starts.append(round(width*.99))
    boxes = []
    cleaned = np.zeros_like(mask)
    for index, (left, right) in enumerate(zip(starts, starts[1:])):
        cell = mask[:, left:right]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cell)
        tall = [i for i in range(1, count) if stats[i,3] >= height*.30
                and (not robust or stats[i,2] >= height*.08)]
        if not tall:
            return None
        body = max(tall, key=lambda i: stats[i,4])
        keep = [body]
        if index == 0:
            keep.extend(i for i in range(1, count) if i != body and
                        stats[i,4] >= max(3,round(height*.08)) and stats[i,3] >= height*.035
                        and (not robust or stats[i,2]>=height*.075))
        elif robust:
            bx,by,bw,bh,_ = stats[body]
            for i in range(1, count):
                x,y,w,h,area = stats[i]
                gap = max(bx-(x+w),x-(bx+bw),0)
                vertical_overlap = min(y+h,by+bh)-max(y,by)
                if (i != body and gap <= height*.085 and
                        vertical_overlap >= min(h,bh)*.45 and
                        area >= max(4,round(height*.10)) and h >= height*.12 and
                        max(x+w,bx+bw)-min(x,bx) <= pitch*.92):
                    keep.append(i)
        glyph = np.isin(labels, keep).astype(np.uint8)
        x,y,w,h = cv2.boundingRect(glyph)
        if not .035*height <= w <= 1.10*pitch or h < height*(.36 if robust else .42):
            return None
        if robust and index == 0 and w < .23*height:
            return None
        central = glyph[round(.24*height):round(.76*height)] if robust else glyph
        limit = height*(.16 if robust else .10)
        if index > 0 and np.count_nonzero(central[:,0]) > limit:
            return None
        if index < expected-1 and np.count_nonzero(central[:,-1]) > limit:
            return None
        cleaned[:,left:right] = glyph*255
        if robust:
            # Include faint strokes adjacent to the detected foreground, while
            # keeping the source crop inside the detected inter-character gaps.
            margin = max(1, round(height*.065))
            boxes.append([max(left,left+x-margin), max(0,y-margin//2),
                          min(right,left+x+w+margin), min(height,y+h+margin//2)])
        else:
            boxes.append([left+x,y,left+x+w,y+h])
    heights = [y2-y1 for _,y1,_,y2 in boxes]
    if max(heights) > (1.52 if robust else 1.35)*min(heights):
        return None
    return boxes, cleaned


def layout_components(image, color, expected, *, green_band=(.18,.85), threshold_scale=1.0):
    """Recover glyphs using the row layout and color of the plate."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    light = color in ('蓝色', '黑色')
    mode = cv2.THRESH_BINARY if light else cv2.THRESH_BINARY_INV
    top_fraction, bottom_fraction = green_band if color == '绿色' else (.18,.85)
    threshold_area = gray[round(top_fraction*height):round(bottom_fraction*height)] if color == '绿色' else gray
    threshold = cv2.threshold(threshold_area, 0, 255, mode+cv2.THRESH_OTSU)[0]
    mask = cv2.threshold(gray, threshold*threshold_scale, 255, mode)[1]
    if color == '黑色':
        blue, green, red = cv2.split(image)
        mask[(red.astype(int)-green > 28) & (red.astype(int)-blue > 25)] = 255
    double = color == '黄色' and expected == 7 and 1.25 <= width/height < 2.4
    rows = [(round(.02*height),round(.42*height),2),
            (round(.42*height),round(.84*height),5)] if double else [
            (round(top_fraction*height),round(bottom_fraction*height),expected)]
    clean = np.zeros_like(mask)
    boxes = []
    for top,bottom,count in rows:
        band = mask[top:bottom].copy()
        band[:, :round(width*.022)] = band[:, round(width*.985):] = 0
        row_height = bottom-top
        n, labels, stats, _ = cv2.connectedComponentsWithStats(band)
        def is_rail(index):
            x,y,w,h,_ = stats[index]
            return (
                (x <= .06*width and h >= .92*row_height and w <= .27*height)
                or (x+w >= .95*width and w <= .12*height)
                or (double and x >= .89*width)
            )
        body = []
        for index in range(1,n):
            x,y,w,h,area = stats[index]
            if (h >= row_height*(.44 if color == '白色' else .55)
                and area >= row_height*.7 and w <= width*(.26 if double else .19)
                and (color != '白色' or y+h >= row_height*.77)
                and not is_rail(index)):
                body.append(index)
        body.sort(key=lambda i: stats[i,0])
        # Fragmented province glyphs are recovered from the region left of glyph two.
        if len(body) not in (count-1,count):
            return None
        offset = len(body)-(count-1)
        if offset == 0 and color == '白色':
            return None
        if offset == 0 or (color in ('绿色','黄色','黑色') and (not double or count == 2)):
            remaining = body[offset:]
            edge = stats[remaining[0],0]
            if double and count == 2 and offset:
                x, _, w, _, _ = stats[body[0]]
                edge = min(edge, x+w+max(1,round(.04*height)))
            first = [i for i in range(1,n) if stats[i,0]+stats[i,2]<=edge
                     and stats[i,4]>=max(3,row_height*.22)
                     and stats[i,2]<=width*.17
                     and not is_rail(i)]
            groups = [first]+[[i] for i in remaining]
        else:
            groups = [[i] for i in body]
        for position, group in enumerate(groups):
            glyph = np.isin(labels,group).astype(np.uint8)
            x,y,w,h = cv2.boundingRect(glyph)
            if w < 2 or h < row_height*.50:
                return None
            grow = round(height*.05) if color == '绿色' else 0
            # Tighter row bands may remove a disconnected roof from the
            # province glyph. Keep its original pixels in that slot.
            glyph_top = max(0,top+y-grow)
            if color == '绿色' and position == 0 and top_fraction > .18:
                glyph_top = min(glyph_top,round(.14*height))
            boxes.append([x,glyph_top,x+w,min(height,top+y+h+grow)])
            clean[top:bottom][glyph>0] = 255
    for a,b in zip(boxes,boxes[1:]):
        overlap = a[2]-b[0]
        if overlap > 0 and min(a[3],b[3]) > max(a[1],b[1]):
            if color not in ('白色','绿色') or overlap > max(2,round(.025*height)):
                return None
            a[2] = b[0] = (a[2]+b[0])//2
    return boxes, mask, clean


def segment(image, color, expected, *, diagnostics=None):
    state = diagnostics if diagnostics is not None else {}
    if color not in ('绿色', '蓝色') and expected in PLATE_LENGTHS.get(color, ()):
        candidate = layout_components(image, color, expected)
        if candidate is not None:
            state['method'] = 'layout_components'
            return candidate
    try:
        return _segment_components(image, color, expected, diagnostics=state)
    except ValueError as error:
        height, width = image.shape[:2]
        if expected not in PLATE_LENGTHS.get(color, ()) or width < height*2.4:
            raise
        boxes = state["boxes"]
        edge_sliver = any(
            x2-x1 <= height*.08 and (x1 <= width*.035 or x2 >= width*.965)
            for x1,_,x2,_ in boxes
        )
        if (str(error).startswith('Character crop overlaps') and len(boxes)==expected
                and not edge_sliver
                and all(a[2] <= b[0] for a,b in zip(boxes, boxes[1:]))
                and max(x2-x1 for x1,_,x2,_ in boxes) <= .95*width/expected):
            state['method'] = 'isolated_padding'
            return boxes, state['mask'], state['clean']
        if color == '绿色':
            for band in ((.18,.85),(.23,.79),(.25,.72)):
                for threshold_scale in (1.0,.92,.84):
                    candidate = layout_components(image, color, expected, green_band=band,
                                                  threshold_scale=threshold_scale)
                    if candidate is not None:
                        state['method'] = 'layout_components'
                        return candidate
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if color in ('绿色', '黄色', '白色'):
            gray = cv2.bitwise_not(gray)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5,round(height*.38))|1, max(5,round(height*.21))|1))
        enhanced = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        local = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        local[:round(.15*height)] = local[round(.85*height):] = 0
        local[:,:round(.035*width)] = local[:,round(.98*width):] = 0
        for mask in (state['mask'], local):
            candidate = projection_boxes(mask, expected)
            if candidate is not None:
                boxes, clean = candidate
                state['method'] = 'projection_gaps'
                return boxes, mask, clean
        if color in ('绿色', '黑色', '黄色', '白色'):
            block = max(7, round(height*.33)|1)
            adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block, -9)
            adaptive[:round(.15*height)] = adaptive[round(.86*height):] = 0
            global_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            global_mask[:round(.16*height)] = global_mask[round(.84*height):] = 0
            masks = (state['mask'], local, adaptive, global_mask) if color == '绿色' else (global_mask, local, adaptive)
            for original in masks:
                mask = original.copy()
                mask[:, :round(.025*width)] = mask[:, round(.975*width):] = 0
                for shift, stretch in ((0,1),(-.025,1),(.025,1),(0,.9),(0,1.1),(-.045,.88),(.045,1.12)):
                    candidate = projection_boxes(mask, expected, robust=True, shift=shift, stretch=stretch)
                    if candidate is not None:
                        boxes, clean = candidate
                        state['method'] = 'adaptive_projection'
                        return boxes, mask, clean
            # A long frame rail can connect several otherwise separate glyphs.
            for original in masks:
                rail_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5,round(.20*width)),1))
                rails = cv2.morphologyEx(original, cv2.MORPH_OPEN, rail_kernel)
                mask = cv2.subtract(original, rails)
                mask[:, :round(.035*width)] = mask[:, round(.98*width):] = 0
                for shift in (0,-.04,.04):
                    candidate = projection_boxes(mask, expected, robust=True, shift=shift)
                    if candidate is not None:
                        boxes, clean = candidate
                        state['method'] = 'rail_filtered_projection'
                        return boxes, mask, clean
        candidate = layout_components(image, color, expected)
        if candidate is not None:
            state['method'] = 'layout_components'
            return candidate
        raise


def process(source, output, text, color):
    image = cv2.imdecode(np.fromfile(str(source),np.uint8),cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f'Unreadable image: {source}')
    output.mkdir(parents=True,exist_ok=True)
    def save(name, data): cv2.imencode('.png', data)[1].tofile(str(output/name))
    diagnostics = {}
    try:
        boxes, mask, clean = segment(image, color, len(text), diagnostics=diagnostics)
    except ValueError:
        if diagnostics:
            save('foreground_mask.png', diagnostics['mask'])
            save('filtered_components.png', diagnostics['clean'])
            overlay = image.copy()
            for x1,y1,x2,y2 in diagnostics['boxes']:
                cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(0,153,255),1)
            save('candidate_boxes.png', overlay)
            (output/'mask_kind.txt').write_text(diagnostics['mask_kind'], encoding='utf-8')
        raise
    save('foreground_mask.png', mask)
    save('filtered_components.png', clean)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    height, width = image.shape[:2]
    frame_w = max(x2-x1 for x1,_,x2,_ in boxes) + 2*max(2, round(height*.03))
    frame_h = max(y2-y1 for _,y1,_,y2 in boxes) + 2*max(3, round(height*.045))
    frames = []
    for x1,y1,x2,y2 in boxes:
        left = (x1+x2-frame_w)//2
        top = (y1+y2-frame_h)//2
        frames.append((left, top, left+frame_w, top+frame_h))
    pad_left = max(0, -min(x1 for x1,_,_,_ in frames))
    pad_top = max(0, -min(y1 for _,y1,_,_ in frames))
    pad_right = max(0, max(x2 for _,_,x2,_ in frames)-width)
    pad_bottom = max(0, max(y2 for _,_,_,y2 in frames)-height)
    padded = cv2.copyMakeBorder(image,pad_top,pad_bottom,pad_left,pad_right,cv2.BORDER_REPLICATE)
    overlay = Image.fromarray(cv2.cvtColor(padded,cv2.COLOR_BGR2RGB)).resize((padded.shape[1]*4,padded.shape[0]*4))
    draw = ImageDraw.Draw(overlay)
    sheet = Image.new('RGB',(len(text)*145+30,270),'#eeeeee')
    sd = ImageDraw.Draw(sheet)
    records = []
    for i,(char,box,frame) in enumerate(zip(text,boxes,frames)):
        x1,y1,x2,y2 = box
        left,top,right,bottom = frame
        px,py = x1-left,y1-top
        margin_right,margin_bottom = right-x2,bottom-y2
        method = diagnostics.get('method')
        if method:
            glyph = image[y1:y2,x1:x2]
            # Pad with the plate background, preserving the original glyph pixels.
            foreground = mask[y1:y2,x1:x2] > 0
            background = glyph[~foreground]
            color_value = np.median(background if background.size else image.reshape(-1,3),axis=0)
            centered = np.empty((frame_h,frame_w,3),dtype=np.uint8)
            centered[:] = color_value
            centered[py:py+y2-y1,px:px+x2-x1] = glyph
        else:
            centered = padded[top+pad_top:bottom+pad_top,left+pad_left:right+pad_left]
        name = f'{source.stem}_char_{i:02d}'
        save(name+'.png',centered)
        offset = [(px-margin_right)/2,(py-margin_bottom)/2]
        item = {'image':name+'.png','character_index':i,'character':char,
                'label_source':'plate_OCR_not_independent_character_recognition',
                'source_plate':str(source.resolve()),'plate_text':text,'plate_color':color,
                'bbox_xyxy_exclusive':box,'output_glyph_bbox_xyxy':[px,py,px+x2-x1,py+y2-y1],
                'crop_bbox_xyxy_exclusive':list(box if method else frame),'output_size_wh':[frame_w,frame_h],
                'padding_ltrb':[px,py,margin_right,margin_bottom],'glyph_bbox_center_offset_pixels':offset,
                'method':method or 'color_otsu_connected_components_fragment_merge',
                'review_status':'automatic_candidate'}
        (output/(name+'.json')).write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding='utf8')
        records.append(item)
        shown = box if method else frame
        lx,ty,rx,by = np.array(shown) + [pad_left,pad_top,pad_left,pad_top]
        draw.rectangle((lx*4,ty*4,rx*4-1,by*4-1),outline='#ff3333',width=3)
        draw.text((lx*4,max(0,ty*4-28)),str(i),font=font,fill='#ff3333')
        picture = Image.fromarray(cv2.cvtColor(centered,cv2.COLOR_BGR2RGB))
        scale = min(120/frame_w,180/frame_h)
        picture = picture.resize((round(frame_w*scale),round(frame_h*scale)),Image.Resampling.LANCZOS)
        # Center the padded glyph inside its display card as well.
        sheet.paste(picture,(20+i*145+(120-picture.width)//2,20+(180-picture.height)//2))
        sd.text((35+i*145,215),f'{i}  {char}',font=font,fill='black')
    overlay.save(output/'segmentation_overlay.png')
    sheet.save(output/'characters_montage.png')
    (output/'manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
    return records


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--text',required=True,help='Whole-plate OCR text; labels remain OCR predictions')
    p.add_argument('--color',choices=['蓝色','绿色'],required=True)
    a=p.parse_args()
    r=process(a.source,a.output,a.text,a.color)
    print(f'{len(r)} characters saved; geometric centering checked')
