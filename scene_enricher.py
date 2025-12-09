# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
from tqdm import tqdm

from utils import load_config


class SceneEnricher:
    """
    Обогащение сцен метаданными через Gemini Vision
    Добавляет: персонажей, действия, настроение, объекты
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
        
        # Кэш для оптимизации (если перезапускаем)
        self.enrichment_cache = {}
        
        print("✅ SceneEnricher инициализирован")
    
    def load_scene_index(self, scene_index_path: str) -> List[Dict]:
        """Загрузка базового индекса сцен"""
        with open(scene_index_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def load_character_database(self) -> Optional[Dict]:
        """
        Загрузка базы персонажей (если есть character_detector)
        Помогает Gemini правильно идентифицировать лица
        """
        character_frames_path = os.path.join(
            self.cfg["paths"]["cache_dir"],
            "character_frames.json"
        )
        
        if not Path(character_frames_path).exists():
            print("⚠️  character_frames.json не найден")
            print("   Рекомендую запустить: python src/character_detector.py")
            print("   (но можно продолжить без него)\n")
            return None
        
        with open(character_frames_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Извлекаем список персонажей
        characters = list(data.get("characters", {}).keys())
        print(f"✅ Загружено {len(characters)} персонажей из character database")
        
        return {"characters": characters}
    
    def analyze_frame(
        self, 
        frame_path: str, 
        scene_id: int,
        known_characters: Optional[List[str]] = None
    ) -> Dict:
        """
        Анализ одного кадра через Gemini Vision
        
        Args:
            frame_path: Путь к кадру
            scene_id: ID сцены
            known_characters: Список известных персонажей (подсказка для Gemini)
        
        Returns:
            Словарь с метаданными
        """
        # Проверка кэша
        if scene_id in self.enrichment_cache:
            return self.enrichment_cache[scene_id]
        
        try:
            image = Image.open(frame_path)
            
            # Формируем prompt
            character_hint = ""
            if known_characters:
                character_hint = f"\nKnown characters in this movie: {', '.join(known_characters)}"
            
            prompt = f"""Analyze this movie frame in detail.{character_hint}

Your task: Extract structured information for video editing.

Return ONLY valid JSON (no markdown, no explanation):
{{
  "characters_present": ["character_name1", "character_name2"],
  "primary_character": "main character in frame (or null)",
  "scene_type": "action/dialogue/establishing/emotional/transition",
  "location": "brief location description",
  "action": "what's happening (verb phrase, 5-10 words)",
  "mood": "tense/calm/joyful/sad/dramatic/mysterious/etc",
  "key_objects": ["object1", "object2", "object3"],
  "shot_composition": "wide/medium/closeup/extreme_closeup",
  "lighting": "bright/dim/dark/dramatic/natural"
}}

Rules:
- If no characters visible, use empty array []
- Be specific but concise
- Use lowercase for character names
- action should be descriptive (e.g., "woman typing on laptop", "two people arguing")
"""
            
            response = self.gemini.generate_content([prompt, image])
            result_text = response.text.strip()
            
            # Очистка от markdown
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            metadata = json.loads(result_text)
            
            # Кэшируем
            self.enrichment_cache[scene_id] = metadata
            
            return metadata
        
        except Exception as e:
            print(f"  ⚠️  Ошибка анализа scene {scene_id}: {e}")
            
            # Fallback metadata
            return {
                "characters_present": [],
                "primary_character": None,
                "scene_type": "unknown",
                "location": "unknown",
                "action": "unknown",
                "mood": "neutral",
                "key_objects": [],
                "shot_composition": "medium",
                "lighting": "natural",
                "error": str(e)
            }
    
    def calculate_narrative_importance(self, scene: Dict, metadata: Dict) -> float:
        """
        Эвристика важности сцены (0.0 - 1.0)
        Используется для приоритизации при подборе
        """
        score = 0.5  # базовый
        
        # Персонажи → важнее
        if metadata.get("characters_present"):
            score += 0.2
        
        # Closeup → важнее (обычно ключевые моменты)
        if metadata.get("shot_composition") in ["closeup", "extreme_closeup"]:
            score += 0.15
        
        # Action/emotional → важнее чем establishing
        if metadata.get("scene_type") in ["action", "emotional"]:
            score += 0.1
        
        # Драматичное освещение → важнее
        if metadata.get("lighting") in ["dramatic", "dark"]:
            score += 0.05
        
        return min(score, 1.0)
    
    def determine_movie_act(self, scene: Dict, total_duration: float) -> int:
        """
        Определение акта фильма (1, 2, 3) по времени
        Простая эвристика: 25% / 50% / 25%
        """
        position = scene["start_time"] / total_duration
        
        if position < 0.25:
            return 1
        elif position < 0.75:
            return 2
        else:
            return 3
    
    def enrich_scenes(
        self,
        scene_index_path: str = None,
        output_path: str = None,
        batch_size: int = 10,
        skip_existing: bool = True
    ) -> List[Dict]:
        """
        Обогащение всех сцен метаданными
        
        Args:
            scene_index_path: Путь к scene_index.json
            output_path: Путь для сохранения enriched_scene_index.json
            batch_size: Размер батча для Gemini (для rate limiting)
            skip_existing: Пропускать уже обогащенные сцены
        
        Returns:
            Список обогащенных сцен
        """
        # Дефолтные пути
        if scene_index_path is None:
            scene_index_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "scene_index.json"
            )
        
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "enriched_scene_index.json"
            )
        
        print("📄 Загружаю scene_index.json...")
        scenes = self.load_scene_index(scene_index_path)
        
        print(f"✅ Загружено {len(scenes)} сцен\n")

        # 🔧 Fix Windows paths on macOS/Linux
        for s in scenes:
            if "frame_path" in s:
                s["frame_path"] = s["frame_path"].replace("\\", "/")

        # ⚠️ Берём только каждый десятый кадр (пример: из 2000 → 200)
        scenes = scenes[::10]
        print(f"📉 После фильтрации оставлено {len(scenes)} сцен (каждый 10-й кадр)\n")
                
        # Загрузка character database
        char_db = self.load_character_database()
        known_characters = char_db["characters"] if char_db else None
        
        # Проверка: может уже обогащали?
        if skip_existing and Path(output_path).exists():
            print("📂 Обнаружен enriched_scene_index.json")
            
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            
            if len(existing) == len(scenes):
                print("✅ Все сцены уже обогащены!")
                
                choice = input("\nПерезаписать? (y/n): ").strip().lower()
                if choice != 'y':
                    return existing
        
        # Вычисляем общую длительность для movie_act
        total_duration = max(s["end_time"] for s in scenes)
        
        # Обогащение
        print("🧠 Начинаю обогащение через Gemini Vision...")
        print(f"   (это займет ~{len(scenes) * 2 / 60:.1f} минут)\n")
        
        enriched_scenes = []
        
        for i, scene in enumerate(tqdm(scenes, desc="Enriching scenes")):
            # Базовая информация
            enriched = scene.copy()
            
            # Gemini Vision анализ
            metadata = self.analyze_frame(
                scene["frame_path"],
                scene["id"],
                known_characters
            )
            
            # Добавляем metadata
            enriched.update({
                "characters": metadata.get("characters_present", []),
                "primary_character": metadata.get("primary_character"),
                "scene_type": metadata.get("scene_type", "unknown"),
                "location": metadata.get("location", "unknown"),
                "action_description": metadata.get("action", "unknown"),
                "mood": metadata.get("mood", "neutral"),
                "key_objects": metadata.get("key_objects", []),
                "shot_composition": metadata.get("shot_composition", "medium"),
                "lighting": metadata.get("lighting", "natural"),
                
                # Дополнительные вычисляемые поля
                "movie_act": self.determine_movie_act(scene, total_duration),
                "narrative_importance": self.calculate_narrative_importance(scene, metadata)
            })
            
            enriched_scenes.append(enriched)
            
            # Rate limiting (пауза каждые N сцен)
            if (i + 1) % batch_size == 0:
                import time
                time.sleep(1)  # небольшая пауза
        
        # Сохранение
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(enriched_scenes, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Enriched scene index сохранен: {output_path}")
        
        # Статистика
        self._print_enrichment_stats(enriched_scenes)
        
        return enriched_scenes
    
    def _print_enrichment_stats(self, scenes: List[Dict]):
        """Вывод статистики обогащения"""
        print(f"\n📊 Статистика обогащения:")
        
        # Персонажи
        all_characters = set()
        scenes_with_chars = 0
        
        for s in scenes:
            if s.get("characters"):
                scenes_with_chars += 1
                all_characters.update(s["characters"])
        
        print(f"   Уникальных персонажей: {len(all_characters)}")
        print(f"   Сцен с персонажами: {scenes_with_chars}/{len(scenes)}")
        
        if all_characters:
            print(f"   Персонажи: {', '.join(sorted(all_characters))}")
        
        # Типы сцен
        scene_types = {}
        for s in scenes:
            st = s.get("scene_type", "unknown")
            scene_types[st] = scene_types.get(st, 0) + 1
        
        print(f"\n   Типы сцен:")
        for st, count in sorted(scene_types.items(), key=lambda x: -x[1]):
            print(f"      {st}: {count}")
        
        # Композиция
        compositions = {}
        for s in scenes:
            comp = s.get("shot_composition", "unknown")
            compositions[comp] = compositions.get(comp, 0) + 1
        
        print(f"\n   Композиция:")
        for comp, count in sorted(compositions.items(), key=lambda x: -x[1]):
            print(f"      {comp}: {count}")
        
        # Importance distribution
        importance_scores = [s.get("narrative_importance", 0.5) for s in scenes]
        avg_importance = sum(importance_scores) / len(importance_scores)
        
        print(f"\n   Средняя важность: {avg_importance:.2f}")
        
        high_importance = len([s for s in importance_scores if s > 0.7])
        print(f"   Высокоприоритетных сцен: {high_importance}")


def main():
    """Основной запуск"""
    
    print("🎬 Scene Enricher - Gemini Vision Analysis\n")
    
    try:
        enricher = SceneEnricher()
        
        # Проверка scene_index.json
        scene_index_path = os.path.join(
            enricher.cfg["paths"]["cache_dir"],
            "scene_index.json"
        )
        
        if not Path(scene_index_path).exists():
            print("❌ scene_index.json не найден!")
            print("   Сначала запусти: python src/video_indexer.py")
            return
        
        # Запуск обогащения
        enriched_scenes = enricher.enrich_scenes()
        
        print("\n✅ Готово!")
        print("\n📝 Что дальше:")
        print("   1. Запусти context analyzer:")
        print("      python src/gemini_context_analyzer.py")
        print("\n   Или проверь результаты:")
        print("      cat data/projects/.../cache/enriched_scene_index.json | jq '.[0]'")
    
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()