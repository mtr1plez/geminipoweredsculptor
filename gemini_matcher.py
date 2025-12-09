# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from gemini_director import ContextAwareDirector
from utils import load_config


class ContextAwareMatcher:
    """
    Финальный матчер v2.0: shots → конкретные кадры (context-aware)
    Использует enriched scenes + narrative context
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.director = ContextAwareDirector(config_path)
    
    def match_all_shots(
        self,
        shots_path: str = None,
        output_path: str = None
    ) -> List[Dict]:
        """
        Подбор кадров для всех shots (CONTEXT-AWARE)
        
        Args:
            shots_path: Путь к gemini_shots_v2.json
            output_path: Путь для сохранения edit_plan.json
        
        Returns:
            Edit plan с выбранными кадрами
        """
        # Дефолтные пути
        if shots_path is None:
            shots_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_shots_v2.json"
            )
        
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_edit_plan_v2.json"
            )
        
        # Проверка наличия файлов
        if not Path(shots_path).exists():
            raise FileNotFoundError(
                f"gemini_shots_v2.json не найден: {shots_path}\n"
                "Сначала запусти: python src/gemini_director_v2.py"
            )
        
        print("📄 Загружаю shots...")
        with open(shots_path, 'r', encoding='utf-8') as f:
            shots_data = json.load(f)
        
        shots = shots_data['shots']
        print(f"✅ Загружено {len(shots)} shots\n")
        
        # Загрузка обогащенных сцен и эмбеддингов
        enriched_scenes, frame_embeddings, frame_files = self.director.load_enriched_scenes()
        
        # Подбор кадров для каждого shot
        print("🎯 LEVEL 2: Подбираю кадры (context-aware)...\n")
        
        edit_plan = []
        
        for i, shot in enumerate(tqdm(shots, desc="Matching shots"), 1):
            print(f"\n[{i}/{len(shots)}] Shot: {shot['text'][:60]}...")
            print(f"  Type: {shot['shot_type']} | Duration: {shot['duration']:.1f}s")
            
            if shot.get('character_focus'):
                print(f"  Character: {shot['character_focus']}")
            
            # Context-aware подбор кадров
            selected_frames = self.director.select_scenes_for_shot(
                shot,
                enriched_scenes,
                frame_embeddings,
                frame_files
            )
            
            # Формируем entry для edit plan
            if shot['shot_type'] == 'montage':
                # Для монтажа - несколько кадров
                for frame_data in selected_frames:
                    scene = frame_data.get('scene', {})
                    
                    edit_plan.append({
                        'audio_text': shot['text'],
                        'frame_file': str(frame_data['frame']),
                        'shot_type': 'montage',
                        'position_in_montage': frame_data.get('position', 0),
                        'total_montage_shots': len(selected_frames),
                        'duration': shot['duration'] / len(selected_frames),
                        'mood': shot['mood'],
                        'visual_intent': shot['visual_intent'],
                        'character_focus': shot.get('character_focus'),
                        
                        # НОВОЕ: Enriched metadata
                        'scene_id': scene.get('id'),
                        'scene_characters': scene.get('characters', []),
                        'scene_type': scene.get('scene_type'),
                        'scene_action': scene.get('action_description'),
                        'scene_composition': scene.get('shot_composition'),
                        'narrative_importance': scene.get('narrative_importance', 0.5)
                    })
            else:
                # Для обычных shots - один кадр
                frame_data = selected_frames[0]
                scene = frame_data.get('scene', {})
                
                edit_plan.append({
                    'audio_text': shot['text'],
                    'frame_file': str(frame_data['frame']),
                    'shot_type': shot['shot_type'],
                    'duration': shot['duration'],
                    'mood': shot['mood'],
                    'visual_intent': shot['visual_intent'],
                    'confidence': frame_data.get('confidence', 'unknown'),
                    'reasoning': frame_data.get('reasoning', ''),
                    'character_focus': shot.get('character_focus'),
                    
                    # НОВОЕ: Enriched metadata
                    'scene_id': scene.get('id'),
                    'scene_characters': scene.get('characters', []),
                    'scene_type': scene.get('scene_type'),
                    'scene_action': scene.get('action_description'),
                    'scene_composition': scene.get('shot_composition'),
                    'scene_mood': scene.get('mood'),
                    'narrative_importance': scene.get('narrative_importance', 0.5)
                })
        
        # Сохранение edit plan
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(edit_plan, f, indent=2, ensure_ascii=False)
        
        print(f"\n\n💾 Edit plan сохранен: {output_path}")
        
        # Статистика
        self._print_match_stats(edit_plan)
        
        return edit_plan
    
    def _print_match_stats(self, edit_plan: List[Dict]):
        """Вывод статистики матчинга"""
        print(f"\n📊 Статистика матчинга:")
        print(f"   Всего entries: {len(edit_plan)}")
        
        # По типам
        shot_types = {}
        for entry in edit_plan:
            st = entry['shot_type']
            shot_types[st] = shot_types.get(st, 0) + 1
        
        print(f"\n   По типам shots:")
        for st, count in shot_types.items():
            print(f"      {st}: {count}")
        
        # По персонажам
        character_count = {}
        for entry in edit_plan:
            char = entry.get('character_focus')
            if char:
                character_count[char] = character_count.get(char, 0) + 1
        
        if character_count:
            print(f"\n   По персонажам:")
            for char, count in sorted(character_count.items(), key=lambda x: -x[1]):
                print(f"      {char}: {count} shots")
        
        # Confidence distribution
        confidence_dist = {}
        for entry in edit_plan:
            conf = entry.get('confidence', 'unknown')
            confidence_dist[conf] = confidence_dist.get(conf, 0) + 1
        
        if confidence_dist:
            print(f"\n   Confidence распределение:")
            for conf, count in confidence_dist.items():
                print(f"      {conf}: {count}")
        
        # Scene types
        scene_types = {}
        for entry in edit_plan:
            st = entry.get('scene_type', 'unknown')
            scene_types[st] = scene_types.get(st, 0) + 1
        
        print(f"\n   Типы сцен использованных:")
        for st, count in sorted(scene_types.items(), key=lambda x: -x[1]):
            print(f"      {st}: {count}")
        
        # Compositions
        compositions = {}
        for entry in edit_plan:
            comp = entry.get('scene_composition', 'unknown')
            compositions[comp] = compositions.get(comp, 0) + 1
        
        print(f"\n   Композиции:")
        for comp, count in sorted(compositions.items(), key=lambda x: -x[1]):
            print(f"      {comp}: {count}")
        
        # Total duration
        total_duration = sum(e['duration'] for e in edit_plan)
        print(f"\n   Общая длительность: {total_duration:.1f}s")
        
        # Average importance
        importances = [e.get('narrative_importance', 0.5) for e in edit_plan]
        avg_importance = sum(importances) / len(importances)
        print(f"   Средняя важность сцен: {avg_importance:.2f}")


def main():
    """Основной запуск"""
    
    print("🎬 ContextAwareMatcher v2.0 - Scene Selection\n")
    
    try:
        matcher = ContextAwareMatcher()
        edit_plan = matcher.match_all_shots()
        
        print("\n✅ Готово! Теперь можно:")
        print("   1. Экспортировать timeline:")
        print("      python src/gemini_timeline_exporter.py")
        print("   2. Или сразу рендерить (если есть renderer):")
        print("      python src/gemini_renderer.py")
    
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()