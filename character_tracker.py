# -*- coding: utf-8 -*-
import re
from typing import Dict, List, Optional


class CharacterTracker:
    """
    Отслеживание фокуса персонажей в повествовании
    State machine для context retention
    """
    
    def __init__(self, narrative_context: Dict):
        """
        Args:
            narrative_context: Результат GeminiContextAnalyzer
        """
        self.narrative_context = narrative_context
        
        # State
        self.current_character = None
        self.previous_character = None
        self.character_stack = []  # история упоминаний
        
        # Character database из context
        self.characters = {
            char["name"]: {
                "aliases": char.get("aliases", []),
                "focus_periods": char.get("focus_periods", []),
                "total_mentions": char.get("total_mentions", 0)
            }
            for char in narrative_context.get("characters", [])
        }
        
        print(f"✅ CharacterTracker инициализирован")
        print(f"   Отслеживаю {len(self.characters)} персонажей")
    
    def detect_character_mention(self, text: str, timestamp: float) -> Optional[str]:
        """
        Детекция упоминания персонажа в тексте
        
        Args:
            text: Текст shot'а
            timestamp: Временная метка
        
        Returns:
            Имя персонажа или None
        """
        text_lower = text.lower()
        
        # 1. Прямое упоминание имени
        for char_name, char_data in self.characters.items():
            if char_name.lower() in text_lower:
                return char_name
        
        # 2. Через aliases (she, he, protagonist)
        for char_name, char_data in self.characters.items():
            for alias in char_data["aliases"]:
                # Word boundary check
                if re.search(rf'\b{re.escape(alias.lower())}\b', text_lower):
                    # Проверяем focus_periods - подходит ли timestamp?
                    if self._is_in_focus_period(char_name, timestamp):
                        return char_name
        
        return None
    
    def _is_in_focus_period(self, char_name: str, timestamp: float) -> bool:
        """Проверка: находится ли timestamp в focus period персонажа"""
        char_data = self.characters.get(char_name)
        if not char_data:
            return False
        
        for period in char_data["focus_periods"]:
            if period["start"] <= timestamp <= period["end"]:
                return True
        
        return False
    
    def update_context(
        self, 
        shot_text: str, 
        timestamp: float
    ) -> Dict[str, Optional[str]]:
        """
        Обновление контекста после обработки shot'а
        
        Args:
            shot_text: Текст shot'а
            timestamp: Временная метка
        
        Returns:
            Текущее состояние контекста
        """
        # Детекция персонажа
        mentioned_char = self.detect_character_mention(shot_text, timestamp)
        
        if mentioned_char:
            # Обновляем state
            self.previous_character = self.current_character
            self.current_character = mentioned_char
            
            # Добавляем в историю
            self.character_stack.append({
                "character": mentioned_char,
                "timestamp": timestamp,
                "text_snippet": shot_text[:60]
            })
            
            # Ограничиваем размер стека
            if len(self.character_stack) > 20:
                self.character_stack.pop(0)
        
        return {
            "current_character": self.current_character,
            "previous_character": self.previous_character,
            "mentioned_in_shot": mentioned_char
        }
    
    def get_current_focus(self) -> Optional[str]:
        """Получить текущий фокус персонажа"""
        return self.current_character
    
    def get_character_history(self, last_n: int = 5) -> List[Dict]:
        """Получить последние N упоминаний персонажей"""
        return self.character_stack[-last_n:]
    
    def should_prioritize_character(
        self, 
        character: str, 
        timestamp: float
    ) -> bool:
        """
        Проверка: нужно ли приоритизировать этого персонажа?
        
        Args:
            character: Имя персонажа
            timestamp: Временная метка
        
        Returns:
            True если персонаж в фокусе
        """
        # 1. Это текущий фокус?
        if character == self.current_character:
            return True
        
        # 2. Это предыдущий фокус? (недавно упоминался)
        if character == self.previous_character:
            return True
        
        # 3. В focus period?
        if self._is_in_focus_period(character, timestamp):
            return True
        
        return False
    
    def get_relevant_characters(self, timestamp: float) -> List[str]:
        """
        Получить список релевантных персонажей для timestamp
        
        Args:
            timestamp: Временная метка
        
        Returns:
            Список имен персонажей (приоритизированный)
        """
        relevant = []
        
        # 1. Текущий фокус
        if self.current_character:
            relevant.append(self.current_character)
        
        # 2. Персонажи в focus period
        for char_name in self.characters:
            if self._is_in_focus_period(char_name, timestamp):
                if char_name not in relevant:
                    relevant.append(char_name)
        
        # 3. Предыдущий фокус
        if self.previous_character and self.previous_character not in relevant:
            relevant.append(self.previous_character)
        
        return relevant
    
    def reset_context(self):
        """Сброс контекста (для нового проекта)"""
        self.current_character = None
        self.previous_character = None
        self.character_stack = []


def test_tracker():
    """Тест CharacterTracker"""
    
    # Мок narrative_context
    mock_context = {
        "characters": [
            {
                "name": "lisbeth",
                "aliases": ["she", "hacker", "protagonist"],
                "focus_periods": [
                    {"start": 0, "end": 60, "context": "introduction"},
                    {"start": 120, "end": 200, "context": "analysis"}
                ],
                "total_mentions": 25
            },
            {
                "name": "mikael",
                "aliases": ["he", "journalist"],
                "focus_periods": [
                    {"start": 60, "end": 120, "context": "comparison"}
                ],
                "total_mentions": 15
            }
        ]
    }
    
    tracker = CharacterTracker(mock_context)
    
    # Test 1: Прямое упоминание
    print("\n🧪 Test 1: Прямое упоминание")
    ctx = tracker.update_context("Lisbeth is an amazing character", 10.0)
    print(f"   Current: {ctx['current_character']}")
    assert ctx['current_character'] == "lisbeth"
    
    # Test 2: Alias (she) в focus period
    print("\n🧪 Test 2: Alias в focus period")
    ctx = tracker.update_context("She hacks into the system", 20.0)
    print(f"   Current: {ctx['current_character']}")
    assert ctx['current_character'] == "lisbeth"
    
    # Test 3: Смена персонажа
    print("\n🧪 Test 3: Смена персонажа")
    ctx = tracker.update_context("Mikael, on the other hand, is cautious", 70.0)
    print(f"   Current: {ctx['current_character']}")
    print(f"   Previous: {ctx['previous_character']}")
    assert ctx['current_character'] == "mikael"
    assert ctx['previous_character'] == "lisbeth"
    
    # Test 4: Релевантные персонажи
    print("\n🧪 Test 4: Релевантные персонажи")
    relevant = tracker.get_relevant_characters(75.0)
    print(f"   Relevant at 75s: {relevant}")
    assert "mikael" in relevant
    
    print("\n✅ Все тесты пройдены!")


if __name__ == "__main__":
    test_tracker()