# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv
import google.generativeai as genai

from utils import load_config


class GeminiContextAnalyzer:
    """
    Глобальный анализ транскрипта для понимания структуры повествования
    Один большой запрос → извлекаем контекст для всего эссе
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
        
        print("✅ GeminiContextAnalyzer инициализирован")
    
    def load_transcript(self, transcript_path: str) -> List[Dict]:
        """Загрузка транскрипта"""
        with open(transcript_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def load_enriched_scenes(self, enriched_path: str) -> List[Dict]:
        """Загрузка обогащенных сцен (для подсказок Gemini)"""
        if not Path(enriched_path).exists():
            return None
        
        with open(enriched_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def analyze_full_context(
        self,
        transcript_segments: List[Dict],
        enriched_scenes: List[Dict] = None
    ) -> Dict:
        """
        Глобальный анализ повествования
        
        Args:
            transcript_segments: Сегменты транскрипта
            enriched_scenes: Обогащенные сцены (для извлечения персонажей)
        
        Returns:
            Контекстная структура
        """
        print("\n🧠 Gemini анализирует контекст повествования...")
        print("   (это может занять 30-60 секунд)\n")
        
        # Формируем полный текст с таймингами
        full_text_with_time = []
        for seg in transcript_segments:
            full_text_with_time.append(
                f"[{seg['start']:.1f}s] {seg['text']}"
            )
        
        transcript_text = "\n".join(full_text_with_time)
        
        # Извлекаем известных персонажей из сцен (подсказка)
        known_characters = []
        if enriched_scenes:
            all_chars = set()
            for scene in enriched_scenes:
                all_chars.update(scene.get("characters", []))
            known_characters = sorted(all_chars)
        
        character_hint = ""
        if known_characters:
            character_hint = f"\n\nKnown characters in the movie: {', '.join(known_characters)}"
        
        # Большой аналитический prompt
        prompt = f"""You are analyzing a video essay about a movie. Your goal is to understand the NARRATIVE STRUCTURE and CONTEXT to help with intelligent video editing.

TRANSCRIPT (with timestamps):
{transcript_text}{character_hint}

Extract the following information:

1. **CHARACTERS**: Who is discussed and when?
2. **SPECIFIC MOMENTS**: References to exact movie scenes
3. **NARRATIVE FLOW**: How the essay progresses
4. **TEMPO**: Pacing of the narration
5. **TRANSITIONS**: When focus shifts between topics/characters

Return ONLY valid JSON (no markdown):
{{
  "characters": [
    {{
      "name": "character_name",
      "aliases": ["she", "he", "the protagonist"],
      "focus_periods": [
        {{"start": 10.5, "end": 45.2, "context": "introduction"}},
        {{"start": 120.0, "end": 180.5, "context": "character analysis"}}
      ],
      "total_mentions": 15
    }}
  ],
  
  "specific_moments": [
    {{
      "timestamp": 25.5,
      "description": "narrator references specific movie scene",
      "keywords": ["keyword1", "keyword2"],
      "movie_timestamp_hint": "early in movie / midpoint / climax / etc",
      "confidence": "high/medium/low"
    }}
  ],
  
  "narrative_structure": [
    {{
      "section": "introduction",
      "start": 0.0,
      "end": 30.0,
      "mode": "establishing",
      "description": "brief description of what this section covers"
    }},
    {{
      "section": "character_analysis",
      "start": 30.0,
      "end": 120.0,
      "mode": "analytical",
      "description": "analyzing character development"
    }}
  ],
  
  "tempo_map": [
    {{
      "start": 0.0,
      "end": 30.0,
      "pace": "slow",
      "reasoning": "introduction, setting context",
      "suggested_clip_duration": 4.0
    }},
    {{
      "start": 30.0,
      "end": 60.0,
      "pace": "medium",
      "reasoning": "building argument",
      "suggested_clip_duration": 2.5
    }}
  ],
  
  "topic_transitions": [
    {{
      "timestamp": 45.2,
      "from_topic": "character introduction",
      "to_topic": "plot analysis",
      "transition_type": "smooth/abrupt"
    }}
  ],
  
  "overall_tone": "analytical/enthusiastic/critical/balanced",
  "essay_style": "academic/casual/journalistic/personal"
}}

CRITICAL RULES:
- Use EXACT timestamps from the transcript
- Identify ALL character mentions (even pronouns like "she", "he")
- Mark "specific_moments" when narrator says: "remember when", "in this scene", "that moment where"
- tempo "slow" = contemplative analysis (3-5s clips), "fast" = dynamic/action (1-2s clips)
- Be VERY precise with character focus periods"""

        try:
            response = self.gemini.generate_content(prompt)
            result_text = response.text.strip()
            
            # Очистка
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            context = json.loads(result_text)
            
            print("✅ Контекст извлечен!")
            
            # Статистика
            self._print_context_stats(context)
            
            return context
        
        except Exception as e:
            print(f"❌ Ошибка анализа контекста: {e}")
            print(f"Response text: {response.text if 'response' in locals() else 'N/A'}")
            raise
    
    def _print_context_stats(self, context: Dict):
        """Вывод статистики контекста"""
        print("\n📊 Статистика контекста:\n")
        
        # Персонажи
        characters = context.get("characters", [])
        print(f"   Персонажей упомянуто: {len(characters)}")
        
        for char in characters[:5]:  # первые 5
            name = char.get("name", "unknown")
            mentions = char.get("total_mentions", 0)
            periods = len(char.get("focus_periods", []))
            print(f"      • {name}: {mentions} упоминаний, {periods} фокус-периодов")
        
        if len(characters) > 5:
            print(f"      ... и еще {len(characters) - 5}")
        
        # Specific moments
        moments = context.get("specific_moments", [])
        print(f"\n   Конкретных моментов найдено: {len(moments)}")
        
        if moments:
            print(f"      Примеры:")
            for moment in moments[:3]:
                ts = moment.get("timestamp", 0)
                desc = moment.get("description", "")[:60]
                conf = moment.get("confidence", "unknown")
                print(f"         [{ts:.1f}s] {desc}... (confidence: {conf})")
        
        # Структура
        sections = context.get("narrative_structure", [])
        print(f"\n   Секций повествования: {len(sections)}")
        
        for section in sections[:5]:
            name = section.get("section", "unknown")
            duration = section.get("end", 0) - section.get("start", 0)
            mode = section.get("mode", "unknown")
            print(f"      • {name}: {duration:.1f}s ({mode})")
        
        # Темп
        tempo_map = context.get("tempo_map", [])
        print(f"\n   Карта темпа: {len(tempo_map)} сегментов")
        
        pace_dist = {}
        for t in tempo_map:
            pace = t.get("pace", "unknown")
            pace_dist[pace] = pace_dist.get(pace, 0) + 1
        
        print(f"      Распределение:")
        for pace, count in pace_dist.items():
            print(f"         {pace}: {count} сегментов")
        
        # Общее
        tone = context.get("overall_tone", "unknown")
        style = context.get("essay_style", "unknown")
        print(f"\n   Общий тон: {tone}")
        print(f"   Стиль эссе: {style}")
    
    def save_context(
        self,
        context: Dict,
        output_path: str = None
    ) -> str:
        """
        Сохранение контекста в JSON
        
        Args:
            context: Контекстная структура
            output_path: Путь для сохранения
        
        Returns:
            Путь к файлу
        """
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "narrative_context.json"
            )
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(context, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Контекст сохранен: {output_path}")
        
        return str(output_path)
    
    def run_analysis(
        self,
        transcript_path: str = None,
        enriched_scenes_path: str = None,
        output_path: str = None
    ) -> Dict:
        """
        Полный запуск анализа
        
        Args:
            transcript_path: Путь к транскрипту
            enriched_scenes_path: Путь к обогащенным сценам
            output_path: Путь для сохранения контекста
        
        Returns:
            Контекстная структура
        """
        # Дефолтные пути
        if transcript_path is None:
            # Приоритет: segmented > original
            segmented_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "transcript_segmented.json"
            )
            original_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "transcript.json"
            )
            
            if Path(segmented_path).exists():
                transcript_path = segmented_path
                print("✅ Используем сегментированный транскрипт")
            elif Path(original_path).exists():
                transcript_path = original_path
                print("⚠️  Используем оригинальный транскрипт")
                print("   Для лучших результатов запусти: python src/transcript_segmenter.py\n")
            else:
                raise FileNotFoundError(
                    "transcript.json не найден!\n"
                    "Запусти: python src/audio_transcriber.py"
                )
        
        if enriched_scenes_path is None:
            enriched_scenes_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "enriched_scene_index.json"
            )
        
        # Загрузка данных
        print("📄 Загружаю данные...")
        transcript = self.load_transcript(transcript_path)
        enriched_scenes = self.load_enriched_scenes(enriched_scenes_path)
        
        if enriched_scenes:
            print(f"✅ Транскрипт: {len(transcript)} сегментов")
            print(f"✅ Сцены: {len(enriched_scenes)} (enriched)")
        else:
            print(f"✅ Транскрипт: {len(transcript)} сегментов")
            print("⚠️  Enriched scenes не найдены (необязательно)")
        
        # Анализ
        context = self.analyze_full_context(transcript, enriched_scenes)
        
        # Сохранение
        self.save_context(context, output_path)
        
        return context


def main():
    """Основной запуск"""
    
    print("🎬 Gemini Context Analyzer\n")
    
    try:
        analyzer = GeminiContextAnalyzer()
        context = analyzer.run_analysis()
        
        print("\n✅ Готово!")
        print("\n📝 Что дальше:")
        print("   Теперь можно запустить обновленный director:")
        print("   python src/gemini_director.py")
        print("\n   (он будет использовать narrative_context.json)")
    
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()