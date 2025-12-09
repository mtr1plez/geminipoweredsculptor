# -*- coding: utf-8 -*-
import os
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from utils import load_config
from character_tracker import CharacterTracker


class ContextAwareDirector:
    """
    AI-режиссер с контекстной памятью и пониманием персонажей
    Версия 2.0 - использует enriched scenes + narrative context
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        
        # Загрузка API ключа
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY не найден в .env файле")
        
        genai.configure(api_key=api_key)
        self.gemini = genai.GenerativeModel("gemini-2.0-flash-exp")
        
        # CLIP для pre-filtering
        print(f"🧠 Загружаю CLIP модель...")
        self.clip_model = SentenceTransformer(
            self.cfg["models"]["clip_model"],
            device=self.cfg["models"]["device"]
        )
        
        # НОВОЕ: Загрузка контекста
        self.narrative_context = self._load_narrative_context()
        
        # НОВОЕ: Character tracker
        if self.narrative_context:
            self.character_tracker = CharacterTracker(self.narrative_context)
        else:
            print("⚠️  Narrative context не найден, режим без контекста")
            self.character_tracker = None
        
        # Кэш для оптимизации
        self.shot_cache = {}
        
        print("✅ ContextAwareDirector инициализирован")
    
    def _load_narrative_context(self) -> Optional[Dict]:
        """Загрузка narrative_context.json"""
        context_path = os.path.join(
            self.cfg["paths"]["cache_dir"],
            "narrative_context.json"
        )
        
        if not Path(context_path).exists():
            print("⚠️  narrative_context.json не найден")
            print("   Запусти: python src/gemini_context_analyzer.py")
            return None
        
        with open(context_path, "r", encoding="utf-8") as f:
            context = json.load(f)
        
        print(f"✅ Narrative context загружен")
        print(f"   Персонажей: {len(context.get('characters', []))}")
        print(f"   Секций: {len(context.get('narrative_structure', []))}")
        
        return context
    
    def analyze_script(self, transcript_segments: List[Dict]) -> Dict:
        """
        LEVEL 1: Анализ скрипта и разбивка на shots
        ОБНОВЛЕНО: Использует narrative context для лучшего понимания
        
        Args:
            transcript_segments: Список сегментов транскрипта с таймингами
        
        Returns:
            Структура с shots
        """
        print("\n🎬 Gemini анализирует скрипт (context-aware)...")
        
        # Объединяем текст для анализа
        full_text = "\n".join([seg["text"] for seg in transcript_segments])
        
        # Создаем mapping для восстановления таймингов
        segment_map = []
        for seg in transcript_segments:
            segment_map.append({
                "text": seg["text"],
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["end"] - seg["start"]
            })
        
        # НОВОЕ: Добавляем контекстные подсказки
        context_hints = ""
        if self.narrative_context:
            characters = [c["name"] for c in self.narrative_context.get("characters", [])]
            if characters:
                context_hints += f"\n\nKNOWN CHARACTERS: {', '.join(characters)}"
            
            moments = self.narrative_context.get("specific_moments", [])
            if moments:
                context_hints += f"\n\nSPECIFIC MOMENTS REFERENCED: {len(moments)} moments detected"
        
        prompt = f"""You are a professional video editor working on a video essay about a movie.

TRANSCRIPT (with timing info):
{full_text}{context_hints}

Your task: Analyze this transcript and create VISUAL INSTRUCTIONS for each paragraph/idea.

IMPORTANT: I will provide you with the exact timing from audio later. 
Your job is to specify WHAT should be on screen, not WHEN.

For each distinct idea/paragraph, specify:
1. **text**: The exact text chunk from transcript
2. **shot_type**: 
   - "specific_moment" = exact scene from movie (when narrator says "in this scene", "remember when", etc.)
   - "character_focus" = any scene with this character doing described action
   - "establishing" = wide shot showing location/setting
   - "detail" = close-up of object/face/detail
   - "montage" = series of quick cuts (for analyzing character arc, showing progression)

3. **visual_intent**: What should viewer SEE (be VERY specific!)

4. **search_hints**: Keywords to find this in movie footage (list of strings)

5. **mood**: Visual mood (tense, calm, action, dramatic, reflective, etc.)

6. **timestamp_hint**: (optional) When in movie this likely occurs

7. **character_focus**: (NEW) If discussing a character, specify their name

RULES:
- Break transcript into logical chunks (can be multiple sentences)
- When narrator references specific movie moment → "specific_moment"
- For general character analysis → "character_focus" or "montage"
- Match the NUMBER of chunks to natural paragraph breaks
- ALWAYS specify character_focus when discussing a person

Output ONLY valid JSON (no markdown):
{{
  "shots": [
    {{
      "text": "exact transcript chunk (can be 1-3 sentences)",
      "shot_type": "specific_moment",
      "visual_intent": "Miguel standing on skyscraper edge, dramatic wide shot",
      "search_hints": ["Miguel", "rooftop", "edge", "skyscraper", "wide shot"],
      "mood": "tense",
      "timestamp_hint": "movie opening",
      "character_focus": "miguel"
    }}
  ]
}}"""

        try:
            response = self.gemini.generate_content(prompt)
            result_text = response.text.strip()
            
            # Очистка от markdown
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            shots_data = json.loads(result_text)
            
            # ВАЖНО: Восстанавливаем реальные тайминги из транскрипта
            shots_with_timing = self._match_shots_to_timing(
                shots_data['shots'], 
                segment_map
            )
            
            print(f"✅ Скрипт разбит на {len(shots_with_timing)} shots")
            
            # Статистика
            shot_types = {}
            total_duration = 0
            for shot in shots_with_timing:
                st = shot['shot_type']
                shot_types[st] = shot_types.get(st, 0) + 1
                total_duration += shot['duration']
            
            print(f"   Общая длительность: {total_duration:.1f}s")
            
            print("\n📊 Распределение по типам:")
            for st, count in shot_types.items():
                print(f"   {st}: {count}")
            
            return {'shots': shots_with_timing}
        
        except Exception as e:
            print(f"❌ Ошибка анализа скрипта: {e}")
            print(f"Response text: {response.text if 'response' in locals() else 'N/A'}")
            raise
    
    def load_enriched_scenes(self) -> tuple[List[Dict], np.ndarray, List[Path]]:
        """
        НОВОЕ: Загрузка обогащенных сцен
        
        Returns:
            (enriched_scenes, frame_embeddings, frame_files)
        """
        # Enriched scenes
        enriched_path = os.path.join(
            self.cfg["paths"]["cache_dir"],
            "enriched_scene_index.json"
        )
        
        if not Path(enriched_path).exists():
            print("⚠️  enriched_scene_index.json не найден")
            print("   Запусти: python src/scene_enricher.py")
            print("   Fallback на обычный scene_index.json...")
            
            # Fallback на обычный индекс
            scene_index_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "scene_index.json"
            )
            with open(scene_index_path, "r", encoding="utf-8") as f:
                enriched_scenes = json.load(f)
        else:
            with open(enriched_path, "r", encoding="utf-8") as f:
                enriched_scenes = json.load(f)
            print(f"✅ Загружено {len(enriched_scenes)} обогащенных сцен")
        
        # Embeddings
        embeddings_path = os.path.join(
            self.cfg["paths"]["cache_dir"],
            "embeddings.npy"
        )
        
        print("📂 Загружаю эмбеддинги фреймов...")
        frame_embeddings = np.load(embeddings_path)
        
        # Frame files
        frames_dir = Path(self.cfg["paths"]["frames_dir"])
        frame_files = sorted([
            f for f in frames_dir.iterdir() 
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}
        ])
        
        print(f"✅ Загружено {len(frame_files)} фреймов")
        
        return enriched_scenes, frame_embeddings, frame_files
    
    def select_scenes_for_shot(
        self,
        shot: Dict,
        enriched_scenes: List[Dict],
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """
        LEVEL 2: Подбор конкретных сцен для shot'а (CONTEXT-AWARE)
        
        Args:
            shot: Shot из analyze_script
            enriched_scenes: Обогащенные сцены
            frame_embeddings: CLIP эмбеддинги
            frame_files: Список путей к фреймам
        
        Returns:
            Список выбранных фреймов с метаданными
        """
        shot_type = shot['shot_type']
        timestamp = shot.get('audio_start', 0)
        
        # НОВОЕ: Обновляем character tracker
        if self.character_tracker:
            context_update = self.character_tracker.update_context(
                shot['text'], 
                timestamp
            )
            current_char = context_update['current_character']
        else:
            current_char = shot.get('character_focus')
        
        # НОВОЕ: Фильтруем сцены по персонажу (если есть фокус)
        if current_char:
            candidate_scenes = [
                s for s in enriched_scenes 
                if current_char in [c.lower() for c in s.get('characters', [])]
            ]
            
            if candidate_scenes:
                print(f"  🎯 Фильтр по персонажу: {current_char} ({len(candidate_scenes)} сцен)")
                enriched_scenes = candidate_scenes
            else:
                print(f"  ⚠️  Персонаж {current_char} не найден в сценах, использую все")
        
        # Роутинг по типу
        if shot_type == "specific_moment":
            result = self._find_specific_moment(shot, enriched_scenes, frame_embeddings, frame_files)
        elif shot_type == "montage":
            result = self._build_montage(shot, enriched_scenes, frame_embeddings, frame_files)
        elif shot_type == "character_focus":
            result = self._find_character_shots(shot, enriched_scenes, frame_embeddings, frame_files)
        else:  # establishing, detail
            result = self._find_general_match(shot, enriched_scenes, frame_embeddings, frame_files)
        
        return result
    
    def _match_shots_to_timing(
        self, 
        shots: List[Dict], 
        segment_map: List[Dict]
    ) -> List[Dict]:
        """
        Матчинг shots от Gemini к реальным таймингам из транскрипта
        """
        full_transcript_text = " ".join([seg["text"] for seg in segment_map])
        
        shots_with_timing = []
        current_audio_pos = 0.0
        
        for shot in shots:
            shot_text = shot["text"].strip()
            
            # Находим этот текст в транскрипте
            matched_segments = []
            shot_words = set(shot_text.lower().split())
            
            best_match_start = None
            best_match_segments = []
            
            # Перебираем окна сегментов
            for i in range(len(segment_map)):
                window_segments = []
                window_text = ""
                window_start = segment_map[i]["start"]
                window_end = segment_map[i]["end"]
                
                # Расширяем окно пока не покроем весь shot text
                for j in range(i, len(segment_map)):
                    window_segments.append(segment_map[j])
                    window_text += " " + segment_map[j]["text"]
                    window_end = segment_map[j]["end"]
                    
                    window_words = set(window_text.lower().split())
                    overlap = len(shot_words & window_words) / max(len(shot_words), 1)
                    
                    # Если нашли хорошее совпадение (>70% слов)
                    if overlap > 0.7:
                        if best_match_start is None or window_start < best_match_start:
                            best_match_start = window_start
                            best_match_segments = window_segments[:]
                        break
                    
                    # Если окно стало слишком большим, прекращаем
                    if len(window_segments) > 10:
                        break
            
            # Если нашли совпадение
            if best_match_segments:
                start_time = best_match_segments[0]["start"]
                end_time = best_match_segments[-1]["end"]
                duration = end_time - start_time
            else:
                # Fallback: используем следующие 3-5 секунд
                start_time = current_audio_pos
                duration = 4.0  # дефолтная длина
                end_time = start_time + duration
            
            # НОВОЕ: Адаптируем длительность под темп
            if self.narrative_context:
                duration = self._adjust_duration_by_tempo(start_time, duration)
            
            # Создаем shot с таймингами
            shot_with_timing = shot.copy()
            shot_with_timing["audio_start"] = start_time
            shot_with_timing["audio_end"] = end_time
            shot_with_timing["duration"] = duration
            
            shots_with_timing.append(shot_with_timing)
            
            current_audio_pos = end_time
        
        return shots_with_timing
    
    def _adjust_duration_by_tempo(self, timestamp: float, base_duration: float) -> float:
        """
        НОВОЕ: Адаптация длительности shot'а под темп повествования
        """
        tempo_map = self.narrative_context.get("tempo_map", [])
        
        for tempo_segment in tempo_map:
            if tempo_segment["start"] <= timestamp <= tempo_segment["end"]:
                pace = tempo_segment.get("pace", "medium")
                suggested = tempo_segment.get("suggested_clip_duration", base_duration)
                
                # Применяем коррекцию
                if pace == "slow":
                    return min(base_duration * 1.2, 6.0)  # медленнее, макс 6s
                elif pace == "fast":
                    return max(base_duration * 0.7, 1.0)  # быстрее, мин 1s
                else:
                    return suggested
        
        return base_duration
    
    def _clip_prefilter(
    self,
    search_hints: List[str],
    enriched_scenes: List[Dict],
    frame_embeddings: np.ndarray,
    top_k: int = 50
    ) -> List[int]:
        """
        ОБНОВЛЕНО: CLIP pre-filtering с учетом enriched metadata

        Возвращает ИНДЕКСЫ относительно списка enriched_scenes (т.е. 0..len(enriched_scenes)-1),
        а не глобальные scene id.
        """
        # CLIP semantic search
        query = " ".join(search_hints)
        query_emb = self.clip_model.encode([query], normalize_embeddings=True)

        # Список оригинальных scene id в том же порядке, что и enriched_scenes
        scene_ids = [s["id"] for s in enriched_scenes]

        if len(scene_ids) == 0:
            return []

        # Ограничиваем top_k
        top_k = min(top_k, len(scene_ids))

        # Фильтруем эмбеддинги только для наших сцен (rows correspond to scene_ids order)
        try:
            filtered_embeddings = frame_embeddings[scene_ids]
        except Exception as e:
            print("⚠️ Ошибка при индексировании frame_embeddings по scene_ids:", e)
            # Фолбэк — используем первые N фреймов, чтобы не падать
            filtered_embeddings = frame_embeddings[:len(scene_ids)]

        # scores: (num_scenes, 1)
        scores = filtered_embeddings @ query_emb.T

        # top positions внутри filtered_embeddings (это индексы относительно enriched_scenes)
        top_pos = np.argsort(scores.flatten())[-top_k:][::-1]

        # Явно возвращаем Python int list индексов относительно enriched_scenes
        return [int(p) for p in top_pos]

    def _build_montage(
        self,
        shot: Dict,
        enriched_scenes: List[Dict],
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """
        ОБНОВЛЕНО: Построение монтажа с учетом diversity
        """
        print(f"  🎞️  Строю монтаж: {shot['visual_intent'][:60]}...")
        
        duration = shot['duration']
        num_shots = max(3, min(6, int(duration / 1.5)))
        
        # CLIP находит топ-50 релевантных
        top_indices = self._clip_prefilter(
            shot['search_hints'],
            enriched_scenes,
            frame_embeddings,
            top_k=50
        )
        
        candidate_scenes = [enriched_scenes[i] for i in top_indices]
        
        # НОВОЕ: Фильтруем по diversity (разные типы композиции)
        diverse_candidates = self._ensure_visual_diversity(candidate_scenes, num_shots * 3)
        
        # Берем случайные из diverse набора
        import random
        sample_scenes = random.sample(
            diverse_candidates, 
            min(20, len(diverse_candidates))
        )
        
        sample_frames = [s['frame_path'] for s in sample_scenes]
        images = [Image.open(f) for f in sample_frames]
        
        prompt = f"""TASK: Build a montage sequence.

THEME: {shot['visual_intent']}
MOOD: {shot['mood']}
NUMBER OF SHOTS NEEDED: {num_shots}

From these frames, select {num_shots} that work together as a montage.

Principles:
- Visual variety (wide, medium, closeup)
- Progression/story
- Mood: {shot['mood']}

Return ONLY JSON:
{{
  "selected": [3, 12, 7],
  "sequence_logic": "description"
}}"""

        try:
            response = self.gemini.generate_content([prompt] + images)
            result_text = response.text.strip()
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            result = json.loads(result_text)
            
            montage_frames = [
                {
                    'frame': sample_frames[idx],
                    'scene': sample_scenes[idx],
                    'position': i,
                    'sequence_logic': result.get('sequence_logic', '')
                }
                for i, idx in enumerate(result['selected'][:num_shots])
            ]
            
            print(f"    ✓ Montage: {len(montage_frames)} кадров")
            
            return montage_frames
        
        except Exception as e:
            print(f"    ⚠️  Ошибка монтажа: {e}")
            # Fallback
            return [
                {'frame': sample_frames[i], 'scene': sample_scenes[i], 'position': i}
                for i in range(num_shots)
            ]
    
    def _ensure_visual_diversity(
        self, 
        scenes: List[Dict], 
        target_count: int
    ) -> List[Dict]:
        """
        НОВОЕ: Обеспечение визуального разнообразия в монтаже
        """
        if len(scenes) <= target_count:
            return scenes
        
        # Группируем по композиции
        by_composition = {}
        for scene in scenes:
            comp = scene.get('shot_composition', 'medium')
            if comp not in by_composition:
                by_composition[comp] = []
            by_composition[comp].append(scene)
        
        # Берем равномерно из каждой группы
        diverse = []
        compositions = list(by_composition.keys())
        
        while len(diverse) < target_count and any(by_composition.values()):
            for comp in compositions:
                if by_composition[comp]:
                    diverse.append(by_composition[comp].pop(0))
                    if len(diverse) >= target_count:
                        break
        
        return diverse[:target_count]
    
    def _find_character_shots(
        self,
        shot: Dict,
        enriched_scenes: List[Dict],
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """
        ОБНОВЛЕНО: Поиск кадров с персонажем (уже отфильтровано в select_scenes_for_shot)
        """
        print(f"  👤 Character focus shots")
        
        # Сцены уже отфильтрованы по персонажу
        # Используем CLIP для семантического поиска
        top_indices = self._clip_prefilter(
            shot['search_hints'],
            enriched_scenes,
            frame_embeddings,
            top_k=5
        )
        
        best_scene = enriched_scenes[top_indices[0]]
        
        print(f"    ✓ Выбрана сцена {best_scene['id']}")
        
        return [{
            'frame': best_scene['frame_path'],
            'scene': best_scene
        }]
    
    def _find_general_match(
        self,
        shot: Dict,
        enriched_scenes: List[Dict],
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """
        Общий поиск (establishing, detail) - CLIP
        """
        print(f"  🔍 General match: {shot['shot_type']}")
        
        top_indices = self._clip_prefilter(
            shot['search_hints'],
            enriched_scenes,
            frame_embeddings,
            top_k=1
        )
        
        best_scene = enriched_scenes[top_indices[0]]
        
        return [{
            'frame': best_scene['frame_path'],
            'scene': best_scene
        }]


def main():
    """Тестовый запуск ContextAwareDirector"""
    
    print("🎬 ContextAwareDirector v2.0 - Test Run\n")
    
    director = ContextAwareDirector()
    
    # Проверка транскрипта
    segmented_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "transcript_segmented.json"
    )
    
    transcript_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "transcript.json"
    )
    
    if Path(segmented_path).exists():
        print("✅ Используем сегментированный транскрипт")
        transcript_path = segmented_path
    elif Path(transcript_path).exists():
        print("⚠️  Используем оригинальный транскрипт")
    else:
        print("❌ transcript.json не найден!")
        return
    
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript = json.load(f)
    
    # LEVEL 1: Анализ скрипта
    shots_data = director.analyze_script(transcript)
    
    # Сохраняем результат
    output_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "gemini_shots_v2.json"
    )
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(shots_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Shots сохранены: {output_path}")
    print(f"\n✅ Теперь запусти matcher:")
    print(f"   python src/gemini_matcher_v2.py")


if __name__ == "__main__":
    main()